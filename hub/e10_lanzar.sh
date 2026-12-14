# E10 completo: smoke test con la semilla 0, elección de λ en validación, resto de semillas y arquitectura distinta.
# Uso desde hub/: bash e10_lanzar.sh   (PY=ruta/a/python si python no es el del entorno con torch)
set -eo pipefail
PY=${PY:-python}
mkdir -p salidas_geo/logs

$PY e10_geo.py --semillas 0 2>&1 | tee -a salidas_geo/logs/smoke.log
$PY e10_geo.py --semillas 0 --condiciones geo --lam 0.1 2>&1 | tee -a salidas_geo/logs/smoke.log
$PY e10_geo.py --semillas 0 --condiciones geo --lam 10 2>&1 | tee -a salidas_geo/logs/smoke.log

# regla fijada antes de entrenar: λ = 1 salvo que otro valor gane en validación (acierto final) por más de 0,005
LAM=$($PY -c "
import pandas as pd
val = {l: pd.read_csv(f'salidas_geo/curvas/geo_l{l}_s0.csv').val.iloc[-1] for l in ['0.1', '1', '10']}
mejor = max(val, key=val.get)
print(mejor if val[mejor] > val['1'] + 0.005 else '1')
")
echo "lambda elegido: $LAM" | tee -a salidas_geo/logs/smoke.log

$PY e10_geo.py --semillas 0 1 2 3 4 5 --lam $LAM 2>&1 | tee -a salidas_geo/logs/misma_arquitectura.log
$PY e10_geo.py --semillas 0 1 2 3 4 5 --lam $LAM --ancho 0.5 --condiciones scratch geo control 2>&1 | tee -a salidas_geo/logs/ancho_0.5.log
