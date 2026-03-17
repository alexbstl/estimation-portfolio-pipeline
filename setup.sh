#!/usr/bin/env bash
set -euo pipefail

PYTHON_VERSION="3.13"
VENV_DIR=".venv"

echo "═══ Portfolio Pipeline Setup ═══"

# Check for pyenv or system python
if command -v pyenv &>/dev/null; then
    echo "Using pyenv..."
    # Install python version if not already available
    if ! pyenv versions --bare | grep -q "^${PYTHON_VERSION}"; then
        echo "Installing Python ${PYTHON_VERSION} via pyenv..."
        pyenv install "${PYTHON_VERSION}"
    fi
    pyenv local "${PYTHON_VERSION}"
    PYTHON="$(pyenv which python)"
else
    PYTHON="python3"
    echo "pyenv not found — using system python3"
fi

# Verify python version
PY_VER=$("$PYTHON" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python version: ${PY_VER}"

# Create venv
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in ${VENV_DIR}/..."
    "$PYTHON" -m venv "$VENV_DIR"
fi

# Activate
source "${VENV_DIR}/bin/activate"

# Install deps
echo "Installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo ""
echo "Setup complete. To activate:"
echo "  source ${VENV_DIR}/bin/activate"
echo ""
echo "To collect data and run the pipeline:"
echo "  python run_minvar_longonly_v8.py"
echo ""
echo "To rebalance a portfolio:"
echo "  python rebalance.py --cash 500"
