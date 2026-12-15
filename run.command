#!/bin/bash
# Запуск UI ImageToVector. Можно дважды кликнуть в Finder.
cd "$(dirname "$0")" || exit 1
UV="$(command -v uv || true)"
for c in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do
  [ -z "$UV" ] && [ -x "$c" ] && UV="$c"
done
if [ -z "$UV" ]; then
  echo "uv не найден. Установите: curl -LsSf https://astral.sh/uv/install.sh | sh"
  read -r -p "Нажмите Enter для выхода"; exit 1
fi
exec "$UV" run python app.py "$@"
