#!/bin/bash

PROJECT="Petal-predictor"

echo "Creating project structure for: $PROJECT"


# Data folders
mkdir -p $PROJECT/data/raw
mkdir -p $PROJECT/data/processed
mkdir -p $PROJECT/data/exports

# Notebooks
mkdir -p $PROJECT/notebooks

# Source code
mkdir -p $PROJECT/src

# Outputs
mkdir -p $PROJECT/outputs/charts
mkdir -p $PROJECT/outputs/reports

# Slides
mkdir -p $PROJECT/slides

# Create placeholder notebooks
touch $PROJECT/notebooks/01_data_loading.ipynb
touch $PROJECT/notebooks/02_exploration.ipynb
touch $PROJECT/notebooks/03_feature_engineering.ipynb
touch $PROJECT/notebooks/04_model_training.ipynb
touch $PROJECT/notebooks/05_model_evaluation.ipynb
touch $PROJECT/notebooks/06_visualizations.ipynb

# Create src files
touch $PROJECT/src/__init__.py
touch $PROJECT/src/loader.py
touch $PROJECT/src/preprocess.py
touch $PROJECT/src/features.py
touch $PROJECT/src/classifier.py
touch $PROJECT/src/evaluate.py
touch $PROJECT/src/visualize.py
touch $PROJECT/src/utils.py

# Create .env.example
cat > $PROJECT/.env.example << 'EOF'
# No API keys needed for Iris dataset
EOF

# Create .gitignore
cat > $PROJECT/.gitignore << 'EOF'
# Environment
.env
__pycache__/
*.pyc
*.pyo
.venv/
venv/

# Jupyter
.ipynb_checkpoints/
*.ipynb_checkpoints

# Data (raw data usually not committed)
data/raw/

# OS
.DS_Store
Thumbs.db

# Outputs
outputs/charts/
EOF

# Create requirements.txt
cat > $PROJECT/requirements.txt << 'EOF'
pandas
numpy
matplotlib
seaborn
plotly
jupyter
scikit-learn
EOF

# Create README
cat > $PROJECT/README.md << 'EOF'
# Iris Classification

ML project to classify Iris species (Setosa, Versicolor, Virginica) using petal and sepal measurements.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
