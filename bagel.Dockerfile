FROM ghcr.io/kubeflow/kubeflow/notebook-servers/jupyter

# Set the working directory inside the container
WORKDIR /workspace

ARG TRANSFORMERS_VERSION=4.49.0
ARG ACCELERATE_VERSION=0.34.0
ARG DATASETS_VERSION=3.6.0
ARG EVALUATE_VERSION=0.4.3
ARG SCIKIT_LEARN_VERSION=1.7.0
ARG DEEPSPEED_VERSION=0.17.1
ARG FLASH_ATTN_VERSION=2.5.8
ARG CUTLASS_VERSION=3.9.2

# nvidia container toolkit
# https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html
ENV NVIDIA_VISIBLE_DEVICES all
ENV NVIDIA_DRIVER_CAPABILITIES compute,utility
ENV NVIDIA_REQUIRE_CUDA "cuda>=12.4"

# Switch to root user to install necessary apt packages
USER root
# Install necessary apt packages
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    git-lfs \
    libaio-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libibverbs-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install CUDA 12.4
RUN mamba install -y -q cuda -c nvidia/label/cuda-12.4.1 \
    && mamba clean -a -f -y

# Install Python packages
RUN python3 -m pip install --quiet --no-cache-dir \
    torch==2.5.1 \
    torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu124
RUN python3 -m pip install --no-cache-dir \
    transformers==${TRANSFORMERS_VERSION} \
    accelerate==${ACCELERATE_VERSION} \
    datasets==${DATASETS_VERSION} \
    evaluate==${EVALUATE_VERSION} \
    scikit-learn==${SCIKIT_LEARN_VERSION} \
    deepspeed==${DEEPSPEED_VERSION}
RUN python3 -m pip install --quiet --no-cache-dir \
    flash-attn==${FLASH_ATTN_VERSION} --no-build-isolation
RUN python3 -m pip install --quiet --no-cache-dir \
    kfp==2.11.0 \
    jupyterlab-git==0.50.2

# Copy requirements.txt and install dependencies to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application code into the container
COPY . .

# The data paths (HF_HOME, OUTPUT_FOLDER, IMG_FOLDER) are now passed as
# arguments to the launch script, so these ENV vars are no longer needed.
# We keep HF_HOME as it's a standard environment variable.
ENV HF_HOME=/data/hf_home

# Create directories so the container can run without pre-existing mounts.
# The user-specified output and image folders will be subdirectories of /data.
RUN mkdir -p /data/hf_home