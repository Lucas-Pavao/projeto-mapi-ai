"""
Roda a fase 0 (intervalo seco de 3 h) e a fase 1 (3, 6 e 12 h) da onda 21, na ordem, e a conferência.
Uso, da raiz do projeto-mapi-ai: python analysis/chuva-acumulada/rodar_tudo.py
"""
import comum  # noqa: F401  (ajusta o sys.path)
import acumulado
import classes
import conferencia
import dias_alagamento
import eventos
import regras
import sensibilidade
import curva_x
import serie_hora

GAPS = (3, 6, 12)

if __name__ == "__main__":
    serie_hora.main()
    classes.main()
    eventos.main(GAPS)
    acumulado.main(GAPS)
    regras.main(GAPS)
    dias_alagamento.main()
    conferencia.main()
    sensibilidade.main(GAPS)
    curva_x.main()
