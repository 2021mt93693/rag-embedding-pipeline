#!/bin/bash
# Setup script for RAG Embedding Pipeline

set -e

echo "=========================================="
echo "RAG Embedding Pipeline - Setup"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Found Python $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists. Skipping..."
else
    python3 -m venv venv
    echo "Virtual environment created."
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Copy configuration template if config.yaml doesn't exist
echo ""
if [ -f "config.yaml" ]; then
    echo "config.yaml already exists. Skipping template copy..."
else
    echo "Creating config.yaml from template..."
    cp config.template.yaml config.yaml
    echo "⚠️  IMPORTANT: Edit config.yaml and set your database password!"
fi

# Create data directories
echo ""
echo "Creating data directories..."
mkdir -p ../data/embeddings/chroma_db
echo "Directories created."

echo ""
echo "=========================================="
echo "Next Steps:"
echo "=========================================="
echo ""
echo "1. Edit config.yaml and verify database credentials"
echo ""
echo "2. Initialize the database schema:"
echo "   python main.py --init-db"
echo ""
echo "3. Run the embedding pipeline:"
echo "   python main.py --index"
echo ""
echo "4. Check index status:"
echo "   python main.py --status"
echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
