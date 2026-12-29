export PATH="$HOME/.local/bin:$PATH"
[ -d ~/report_env ] || uv venv -q --python 3.12 ~/report_env
VIRTUAL_ENV=~/report_env uv pip install -q reportlab pypdf pymupdf matplotlib numpy && ~/report_env/bin/python -c "import reportlab,fitz,matplotlib,os;print('reportlab',reportlab.Version, os.path.dirname(matplotlib.__file__))"
