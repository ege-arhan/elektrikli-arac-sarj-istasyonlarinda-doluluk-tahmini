#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Önce README.md içindeki Faz 2 kurulum ve eğitim adımlarını çalıştırın."
  exit 1
fi
for task in acn urban norway; do
  for suffix in .joblib .pt .json _test.npz; do
    if [[ ! -s "reports/faz2/${task}${suffix}" ]]; then
      echo "Eksik dosya: reports/faz2/${task}${suffix}"
      echo "Proje kökünde .venv/bin/python -m src.faz2.train --datasets ${task} çalıştırın."
      exit 1
    fi
  done
done
.venv/bin/python - <<'PY'
from src.faz2.demo import show
for name, row in [('acn', None), ('urban', 87799), ('norway', 4449)]:
    print('\n', name.upper(), ' • Geçmiş test saatinde yeniden tahmin')
    show(name,row)
PY
