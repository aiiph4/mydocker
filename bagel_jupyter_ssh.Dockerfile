FROM ghcr.io/kubeflow/kubeflow/notebook-servers/jupyter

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

# Install necessary apt packages including SSH client and Git tools
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    git-lfs \
    openssh-client \
    ssh \
    curl \
    wget \
    vim \
    nano \
    libaio-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Setup environment for CUTLASS
ENV CUTLASS_PATH=/opt/cutlass
RUN mkdir -pv ${CUTLASS_PATH} \
    && chown -R ${NB_USER}:${NB_GID} ${CUTLASS_PATH}

# Create .ssh directory for the jupyter user
RUN mkdir -p /home/${NB_USER}/.ssh \
    && chown -R ${NB_USER}:${NB_GID} /home/${NB_USER}/.ssh \
    && chmod 700 /home/${NB_USER}/.ssh \
    && touch /home/${NB_USER}/.ssh/known_hosts \
    && chown ${NB_USER}:${NB_GID} /home/${NB_USER}/.ssh/known_hosts \
    && chmod 644 /home/${NB_USER}/.ssh/known_hosts

# Create a script to help with SSH key setup
RUN echo '#!/bin/bash' > /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "Setting up SSH for Git..."' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo ""' >> /usr/local/bin/setup-git-ssh.sh && \
    echo '# Add GitHub to known hosts if not already present' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'if ! grep -q "github.com" ~/.ssh/known_hosts 2>/dev/null; then' >> /usr/local/bin/setup-git-ssh.sh && \
    echo '    echo "Adding GitHub to known hosts..."' >> /usr/local/bin/setup-git-ssh.sh && \
    echo '    ssh-keyscan -H github.com >> ~/.ssh/known_hosts' >> /usr/local/bin/setup-git-ssh.sh && \
    echo '    echo "GitHub added to known hosts."' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'else' >> /usr/local/bin/setup-git-ssh.sh && \
    echo '    echo "GitHub already in known hosts."' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'fi' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo ""' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "1. Generate SSH key pair:"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "   ssh-keygen -t ed25519 -C '\''your_email@example.com'\''"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo ""' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "2. Add the public key to GitHub:"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "   cat ~/.ssh/id_ed25519.pub"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo ""' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "3. Test SSH connection:"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "   ssh -T git@github.com"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo ""' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "4. Clone repository using SSH:"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "   git clone git@github.com:username/repository.git"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo ""' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "5. Configure Git user (if not done already):"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "   git config --global user.name '\''Your Name'\''"' >> /usr/local/bin/setup-git-ssh.sh && \
    echo 'echo "   git config --global user.email '\''your_email@example.com'\''"' >> /usr/local/bin/setup-git-ssh.sh && \
    chmod +x /usr/local/bin/setup-git-ssh.sh && \
    chown ${NB_USER}:${NB_GID} /usr/local/bin/setup-git-ssh.sh

# Create a quick SSH setup script that users can run
RUN echo '#!/bin/bash' > /usr/local/bin/quick-git-setup.sh && \
    echo '# Quick setup for Git with SSH' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "Quick Git SSH Setup"' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "=================="' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo ""' >> /usr/local/bin/quick-git-setup.sh && \
    echo '# Add GitHub to known hosts' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'if ! grep -q "github.com" ~/.ssh/known_hosts 2>/dev/null; then' >> /usr/local/bin/quick-git-setup.sh && \
    echo '    echo "Adding GitHub to known hosts..."' >> /usr/local/bin/quick-git-setup.sh && \
    echo '    ssh-keyscan -H github.com >> ~/.ssh/known_hosts 2>/dev/null' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'fi' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo ""' >> /usr/local/bin/quick-git-setup.sh && \
    echo '# Check if SSH key exists' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'if [ ! -f ~/.ssh/id_ed25519 ]; then' >> /usr/local/bin/quick-git-setup.sh && \
    echo '    echo "No SSH key found. Generating new SSH key..."' >> /usr/local/bin/quick-git-setup.sh && \
    echo '    read -p "Enter your email for SSH key: " email' >> /usr/local/bin/quick-git-setup.sh && \
    echo '    ssh-keygen -t ed25519 -C "$email" -f ~/.ssh/id_ed25519 -N ""' >> /usr/local/bin/quick-git-setup.sh && \
    echo '    echo ""' >> /usr/local/bin/quick-git-setup.sh && \
    echo '    echo "SSH key generated!"' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'else' >> /usr/local/bin/quick-git-setup.sh && \
    echo '    echo "SSH key already exists."' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'fi' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo ""' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "Your public key (copy this to GitHub):"' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "======================================"' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'cat ~/.ssh/id_ed25519.pub' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo ""' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "Next steps:"' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "1. Copy the above public key"' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "2. Go to GitHub → Settings → SSH and GPG keys → New SSH key"' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "3. Paste the public key and save"' >> /usr/local/bin/quick-git-setup.sh && \
    echo 'echo "4. Test with: ssh -T git@github.com"' >> /usr/local/bin/quick-git-setup.sh && \
    chmod +x /usr/local/bin/quick-git-setup.sh && \
    chown ${NB_USER}:${NB_GID} /usr/local/bin/quick-git-setup.sh

# Switch back to the jupyter user
USER $NB_UID

# Configure Git with some default settings
RUN git config --global init.defaultBranch main \
    && git config --global pull.rebase false \
    && git config --global core.editor "nano"

# Install CUDA 12.4
RUN mamba install -y -q cuda -c nvidia/label/cuda-12.4.1 \
    && mamba clean -a -f -y

# Install CUTLASS
RUN git clone --branch v${CUTLASS_VERSION} https://github.com/NVIDIA/cutlass.git /opt/cutlass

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

# Display setup instructions when container starts
RUN echo 'echo "🚀 Container ready!"' >> ~/.bashrc && \
    echo 'echo "Git SSH Setup:"' >> ~/.bashrc && \
    echo 'echo "  • Run '\''quick-git-setup.sh'\'' for automated setup"' >> ~/.bashrc && \
    echo 'echo "  • Run '\''setup-git-ssh.sh'\'' for step-by-step instructions"' >> ~/.bashrc && \
    echo 'echo ""' >> ~/.bashrc