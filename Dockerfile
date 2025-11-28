# -----------------------------
# 1. Use a base Python version
# -----------------------------
FROM python:3.9

# -----------------------------
# 2. Set working directory inside container
# -----------------------------
WORKDIR /app

# -----------------------------
# 3. Copy project files into container
# -----------------------------
COPY . /app

# -----------------------------
# 4. Install dependencies
# -----------------------------
RUN pip install --no-cache-dir -r requirement.txt

# -----------------------------
# 5. Run training script when container starts
# -----------------------------
CMD ["python", "src/models/train.py"]
