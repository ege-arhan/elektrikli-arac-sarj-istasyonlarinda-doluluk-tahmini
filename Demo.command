#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python || ! -f reports/faz2/acn.joblib ]]; then
  echo "Önce README.md içindeki Faz 2 kurulum ve eğitim adımlarını çalıştırın."
  exit 1
fi
.venv/bin/python - <<'PY'
from src.faz2.demo import show
for name, row in [('acn', None), ('urban', 87799), ('norway', 4449)]:
    print('\n', name.upper(), ' • Geçmiş test saatinde yeniden tahmin')
    show(name,row)
PY
