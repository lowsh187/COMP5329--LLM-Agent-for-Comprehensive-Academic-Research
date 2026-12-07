#!/bin/sh
psql --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
    --set ON_ERROR_STOP=1 --set app_password="$POSTGRES_APP_PASSWORD" <<'SQL'
CREATE ROLE research_app LOGIN PASSWORD :'app_password';
ALTER DATABASE research OWNER TO research_app;
CREATE EXTENSION IF NOT EXISTS vector;
SQL
