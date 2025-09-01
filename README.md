# Color Adjustment App (Docker-ready)

This folder contains a FastAPI app for live color adjustment using PyTorch.

## Getting Started

### 1. Build the Docker

```sh
docker compose -f 'docker-compose.yml' up -d --build
```
### 2a. train the model

If you don't have a model the trainer model will train one. You will possible have to restart the docker-compose after you see a model file show up else the app wont start.

### 2b. Access the app

Open [http://localhost:8000](http://localhost:8000) in your browser.

## Folder Structure

- `app.py` - Main FastAPI application
- `my_models.py` - PyTorch model definitions
- `my_dataset.py` - Custom dataset
- `trainer.py` - Model training script
- `main.py` - CLI entry point
- `templates/` - HTML templates
- `static/` - Static files (CSS, JS)

## Development

To run locally:

```sh
pip install -r requirements.txt
uvicorn app.app:app --host localhost --port 8000 --reload
```

## Running with GPU Support on Linux

To enable GPU support when running the Docker container on Linux, you may need to install the NVIDIA Container Toolkit. Follow these steps:

1.  Set up the package repository and the GPG key:

    ```sh
    distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
    curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
    curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
    ```
2.  Install the `nvidia-container-toolkit` package (and dependencies) after updating the package listing:

    ```sh
    sudo apt-get update
    sudo apt-get install -y nvidia-container-toolkit
    ```
3.  Configure the Docker daemon to recognize the NVIDIA Container Runtime:

    ```sh
    sudo nvidia-ctk runtime configure --runtime=docker
    ```
4.  Restart the Docker daemon to complete the installation after setting the default runtime:

    ```sh
    sudo systemctl restart docker
    ```

After completing these steps, the NVIDIA Container Toolkit should be up and running. You can now run the Docker container with GPU support.

_Reference: [https://saturncloud.io/blog/how-to-install-pytorch-on-the-gpu-with-docker/](https://saturncloud.io/blog/how-to-install-pytorch-on-the-gpu-with-docker/)_

Note: If your GPU is not fast enough, or if you are running on CPU, the video may fail to display properly.