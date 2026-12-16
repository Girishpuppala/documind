#!/bin/sh
# Starts the API (default) or the Streamlit UI (SERVICE=ui).
# Hosts like Render tell the app which port to use in $PORT; locally the defaults apply.
set -e
if [ "$SERVICE" = "ui" ]; then
    exec streamlit run ui/streamlit_app.py --server.port "${PORT:-8501}" --server.address 0.0.0.0 \
        --server.headless true --browser.gatherUsageStats false
fi
# --proxy-headers: behind a host's proxy, use the visitor's real IP (needed for rate limiting).
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers --forwarded-allow-ips="*"
