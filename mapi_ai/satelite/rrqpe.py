"""
GOES-East ABI RRQPE (taxa de chuva por satélite, 2 km, disco inteiro a cada 10 min) em 3 caixas sobre o mar a leste do Recife
(onda 16, Fase 6.2). Lê o arquivo público do S3 da NOAA (sem credencial; ~1,5 MB) por faixas de bytes (HTTP Range, blocos de
16 KB): só o metadado do HDF5 e os pedaços (226 x 226 pixels) que cobrem a região, ~150 KB por arquivo; nada fica em disco.

Satélite: GOES-16 até 06/04/2025; GOES-19 depois (GOES-East operacional em 07/04/2025). Bucket `noaa-goes16` / `noaa-goes19`,
prefixo `ABI-L2-RRQPEF/AAAA/DDD/HH/`.

Caixas (definidas antes de olhar qualquer dado; faixa de latitude do Recife ± 0,35°, distância a leste da costa em
-34,87°, 1° de longitude ≈ 110 km a 8° S): C1 = 0–25 km, C2 = 25–60 km, C3 = 60–120 km. Por caixa e imagem: fração de pixels
válidos com taxa > 1 mm/h, percentil 90 da taxa e fração de pixels sem dado (DQF != 0 ou fora do disco).

Limitação a registrar: o RRQPE é só infravermelho; é bom para chuva convectiva e fraco para chuva rasa de nuvem quente, comum
na chuva que vem do mar no Recife.
Uso: python -m mapi_ai.satelite.rrqpe <AAAA-MM-DDTHH:MM> <AAAA-MM-DDTHH:MM> [saída.csv.gz]
"""
from __future__ import annotations

import http.client
import io
import math
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SAIDA = ROOT / "data" / "satelite" / "rrqpe_caixas.csv.gz"
TROCA_G19 = pd.Timestamp("2025-04-07", tz="UTC")
LAT0, DLAT = -8.05, 0.35
COSTA_LON = -34.87
KM_POR_GRAU = 110.0
CAIXAS = {"C1": (0, 25), "C2": (25, 60), "C3": (60, 120)}
LIMIAR_MM_H = 1.0
UA = {"User-Agent": "mapi-pesquisa/1.0"}
BLOCO = 1 << 14


def bucket(t: pd.Timestamp) -> tuple[str, str]:
    return ("noaa-goes19", "G19") if t >= TROCA_G19 else ("noaa-goes16", "G16")


def caixa_bbox(nome: str) -> tuple[float, float, float, float]:
    a, b = CAIXAS[nome]
    return LAT0 - DLAT, LAT0 + DLAT, COSTA_LON + a / KM_POR_GRAU, COSTA_LON + b / KM_POR_GRAU


def _get(url: str, tentativas: int = 3) -> bytes:
    for k in range(tentativas):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if k == tentativas - 1:
                raise
            time.sleep(3 * (k + 1))
    return b""


_CONEXOES: dict[str, http.client.HTTPSConnection] = {}


def _get_faixa(host: str, caminho: str, a: int, b: int) -> tuple[bytes, int]:
    """GET com Range numa conexão mantida aberta por processo (sem novo aperto de mão TLS a cada pedido)."""
    con = _CONEXOES.get(host)
    if con is None:
        con = _CONEXOES[host] = http.client.HTTPSConnection(host, timeout=60)
    try:
        con.request("GET", caminho, headers={**UA, "Range": f"bytes={a}-{b}"})
        r = con.getresponse()
        dado = r.read()
        if r.status != 206:
            raise OSError(f"HTTP {r.status}")
        return dado, int(r.getheader("Content-Range").rsplit("/", 1)[1])
    except Exception:
        con.close()
        _CONEXOES.pop(host, None)
        raise


class ArquivoRemoto(io.RawIOBase):
    """Arquivo HTTP lido por faixas de bytes, com cache por bloco; o h5py abre direto (sem baixar o arquivo inteiro)."""

    def __init__(self, url: str, bloco: int = BLOCO, tentativas: int = 4):
        self.url, self.bloco, self.tentativas, self.pos, self.cache = url, bloco, tentativas, 0, {}
        self.host, self.caminho = re.match(r"https://([^/]+)(/.*)", url).groups()
        self.pedidos = self.bytes_lidos = 0
        self.size = None
        self._bloco(0)                                  # o primeiro pedido traz o tamanho no Content-Range

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _bloco(self, i: int) -> bytes:
        if i in self.cache:
            return self.cache[i]
        a = i * self.bloco
        b = a + self.bloco - 1 if self.size is None else min(self.size, a + self.bloco) - 1
        for k in range(self.tentativas):
            try:
                dado, total = _get_faixa(self.host, self.caminho, a, b)
                if self.size is None:
                    self.size = total
                break
            except Exception:  # noqa: BLE001
                if k == self.tentativas - 1:
                    raise
                time.sleep(2 * (k + 1))
        self.cache[i] = dado
        self.pedidos += 1
        self.bytes_lidos += len(dado)
        return dado

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out = bytearray()
        while len(out) < n:
            i, o = divmod(self.pos + len(out), self.bloco)
            out += self._bloco(i)[o:o + n - len(out)]
        buf[:n] = out
        self.pos += n
        return n


def listar(t: pd.Timestamp) -> list[str]:
    b, _ = bucket(t)
    pref = f"ABI-L2-RRQPEF/{t:%Y}/{t.dayofyear:03d}/{t:%H}/"
    xml = _get(f"https://{b}.s3.amazonaws.com/?list-type=2&prefix={pref}").decode()
    return re.findall(r"<Key>([^<]+)</Key>", xml)


def inicio_varredura(key: str) -> pd.Timestamp:
    s = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key).groups()
    return pd.Timestamp(f"{s[0]}-01-01T{s[2]}:{s[3]}:{s[4]}Z") + pd.Timedelta(days=int(s[1]) - 1)


def proj_params(f) -> dict:
    p = f["goes_imager_projection"].attrs
    g = lambda k: float(np.asarray(p[k]).ravel()[0])
    return {"req": g("semi_major_axis"), "rpol": g("semi_minor_axis"), "h": g("perspective_point_height") + g("semi_major_axis"),
            "lon0": g("longitude_of_projection_origin")}


def latlon_para_xy(lat: float, lon: float, P: dict) -> tuple[float, float]:
    """Inversa da projeção do ABI (GOES-R PUG, vol. 3, 4.2.8): latitude e longitude em graus -> ângulos de varredura (rad)."""
    req, rpol, H = P["req"], P["rpol"], P["h"]
    e2 = (req ** 2 - rpol ** 2) / req ** 2
    phi = math.atan(rpol ** 2 / req ** 2 * math.tan(math.radians(lat)))
    rc = rpol / math.sqrt(1 - e2 * math.cos(phi) ** 2)
    dl = math.radians(lon - P["lon0"])
    sx = H - rc * math.cos(phi) * math.cos(dl)
    sy = -rc * math.cos(phi) * math.sin(dl)
    sz = rc * math.sin(phi)
    return math.asin(-sy / math.sqrt(sx * sx + sy * sy + sz * sz)), math.atan(sz / sx)


def xy_para_latlon(x: np.ndarray, y: np.ndarray, P: dict) -> tuple[np.ndarray, np.ndarray]:
    req, rpol, H = P["req"], P["rpol"], P["h"]
    X, Y = np.meshgrid(x, y)
    a = np.sin(X) ** 2 + np.cos(X) ** 2 * (np.cos(Y) ** 2 + req ** 2 / rpol ** 2 * np.sin(Y) ** 2)
    b = -2 * H * np.cos(X) * np.cos(Y)
    c = H ** 2 - req ** 2
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore"):
        rs = (-b - np.sqrt(disc)) / (2 * a)
        sx, sy, sz = rs * np.cos(X) * np.cos(Y), -rs * np.sin(X), rs * np.cos(X) * np.sin(Y)
        lat = np.degrees(np.arctan(req ** 2 / rpol ** 2 * sz / np.sqrt((H - sx) ** 2 + sy ** 2)))
        lon = P["lon0"] - np.degrees(np.arctan(sy / (H - sx)))
    lat[disc < 0] = np.nan
    lon[disc < 0] = np.nan
    return lat, lon


def estatisticas(rate: np.ndarray, valido: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> dict:
    out = {}
    for nome in CAIXAS:
        la0, la1, lo0, lo1 = caixa_bbox(nome)
        m = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon < lo1)
        v = m & valido
        n, nv = int(m.sum()), int(v.sum())
        out[f"{nome}_frac_gt1"] = float((rate[v] > LIMIAR_MM_H).mean()) if nv else np.nan
        out[f"{nome}_p90_mm_h"] = float(np.quantile(rate[v], 0.9)) if nv else np.nan
        out[f"{nome}_frac_sem_dado"] = float(1 - nv / n) if n else np.nan
        out[f"{nome}_pixels"] = n
    return out


def ler_caixas(fonte) -> dict:
    """fonte: o arquivo inteiro em bytes ou um objeto de arquivo (ArquivoRemoto)."""
    import h5py
    with h5py.File(io.BytesIO(fonte) if isinstance(fonte, (bytes, bytearray)) else fonte, "r") as f:
        P = proj_params(f)
        xs, ys = f["x"], f["y"]
        sx, ox = float(xs.attrs["scale_factor"][0]), float(xs.attrs["add_offset"][0])
        sy, oy = float(ys.attrs["scale_factor"][0]), float(ys.attrs["add_offset"][0])
        cantos = [latlon_para_xy(la, lo, P) for la in (LAT0 - DLAT - 0.05, LAT0 + DLAT + 0.05)
                  for lo in (COSTA_LON - 0.05, COSTA_LON + 120 / KM_POR_GRAU + 0.05)]
        cx = [(x - ox) / sx for x, _ in cantos]
        cy = [(y - oy) / sy for _, y in cantos]
        c0, c1 = int(math.floor(min(cx))) - 2, int(math.ceil(max(cx))) + 3
        r0, r1 = int(math.floor(min(cy))) - 2, int(math.ceil(max(cy))) + 3
        v = f["RRQPE"]
        raw = v[r0:r1, c0:c1].astype(float)
        fill = float(np.asarray(v.attrs["_FillValue"]).ravel()[0])
        esc = float(np.asarray(v.attrs.get("scale_factor", [1.0])).ravel()[0])
        off = float(np.asarray(v.attrs.get("add_offset", [0.0])).ravel()[0])
        dqf = f["DQF"][r0:r1, c0:c1] if "DQF" in f else np.zeros_like(raw)
        x = xs[c0:c1].astype(float) * sx + ox
        y = ys[r0:r1].astype(float) * sy + oy
    lat, lon = xy_para_latlon(x, y, P)
    valido = (raw != fill) & (np.asarray(dqf) == 0) & np.isfinite(lat)
    rate = raw * esc + off
    return estatisticas(rate, valido, lat, lon)


def processar(key: str) -> dict:
    ts = inicio_varredura(key)
    b, sat = bucket(ts)
    arq = ArquivoRemoto(f"https://{b}.s3.amazonaws.com/{key}")
    st = ler_caixas(arq)
    return {"t_varredura": str(ts), "satelite": sat, "arquivo": key.rsplit("/", 1)[-1], **st,
            "_pedidos": arq.pedidos, "_bytes": arq.bytes_lidos}


def _listar_seguro(h: pd.Timestamp) -> list[str]:
    try:
        return listar(h)
    except Exception as e:  # noqa: BLE001
        print("lista falhou", h, e, flush=True)
        return []


def coletar(t0: pd.Timestamp, t1: pd.Timestamp, saida: Path = SAIDA, processos: int = 24,
            dias_por_lote: int = 7) -> pd.DataFrame:
    """Retomável: pula as varreduras que já estão no arquivo de saída. Grava ao fim de cada lote de dias."""
    saida.parent.mkdir(parents=True, exist_ok=True)
    feito = set(pd.read_csv(saida, usecols=["t_varredura"]).t_varredura) if saida.exists() else set()
    with ProcessPoolExecutor(processos) as pool, ThreadPoolExecutor(8) as lista:
        for dia in pd.date_range(t0.floor("D"), t1, freq=f"{dias_por_lote}D"):
            horas = [h for h in pd.date_range(dia, dia + pd.Timedelta(days=dias_por_lote) - pd.Timedelta(hours=1), freq="h")
                     if t0.floor("h") <= h <= t1]
            keys = [k for ks in lista.map(_listar_seguro, horas) for k in ks
                    if t0 <= inicio_varredura(k) <= t1 and str(inicio_varredura(k)) not in feito]
            if not keys:
                continue
            inicio, linhas, falhas = time.time(), [], 0
            futuros = {pool.submit(processar, k): k for k in keys}
            for fu, k in futuros.items():
                try:
                    linhas.append(fu.result())
                except Exception as e:  # noqa: BLE001
                    falhas += 1
                    print("arquivo falhou", k, e, flush=True)
            if linhas:
                df = pd.DataFrame(linhas)
                mb, ped = df.pop("_bytes").sum() / 1e6, df.pop("_pedidos").sum()
                df.sort_values("t_varredura").to_csv(saida, mode="a", header=not saida.exists(), index=False,
                                                     compression="gzip")
                feito |= set(df.t_varredura)
                print(f"{dia:%Y-%m-%d} {len(df)} varreduras, {falhas} falhas, {mb:.1f} MB, {ped} pedidos, "
                      f"{time.time() - inicio:.0f} s", flush=True)
    return pd.read_csv(saida) if saida.exists() else pd.DataFrame()


if __name__ == "__main__":
    a, b = pd.Timestamp(sys.argv[1], tz="UTC"), pd.Timestamp(sys.argv[2], tz="UTC")
    coletar(a, b, Path(sys.argv[3]) if len(sys.argv) > 3 else SAIDA)
