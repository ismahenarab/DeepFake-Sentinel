
#!/bin/bash

# Lancer FastAPI en arrière-plan
uvicorn api:app --host 0.0.0.0 --port 8000 &

# Lancer Streamlit
streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port 8501
