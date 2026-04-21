# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Copy requirement list to the container
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY server.py kb.py ./

# Expose the correct port
ENV PORT=8080
EXPOSE 8080

# Command to run the FastApi application
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port $PORT"]
