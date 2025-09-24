# Dockerfile for cam2bev development
# Supports Python, C++, librealsense SDK, and VS Code remote development
FROM ubuntu:22.04

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    python3 \
    python3-pip \
    python3-venv \
    libssl-dev \
    libusb-1.0-0-dev \
    pkg-config \
    libgtk-3-dev \
    libglfw3-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    && rm -rf /var/lib/apt/lists/*

# Install VS Code server dependencies
RUN apt-get update && apt-get install -y openssh-client

# Set up working directory
WORKDIR /workspace

# Copy project files
COPY . /workspace

# Build librealsense with Python bindings
RUN cd /workspace/librealsense && \
    mkdir -p build && cd build && \
    cmake .. \
      -DBUILD_EXAMPLES=false \
      -DBUILD_GRAPHICAL_EXAMPLES=false \
      -DBUILD_PYTHON_BINDINGS=bool:true && \
    make -j$(nproc) && \
    make install && \
    ldconfig

# Install Python packages
RUN pip install numpy opencv-python pyrealsense2

# Set default command
CMD ["/bin/bash"]
