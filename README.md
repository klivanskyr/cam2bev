# Camera -> BEV using intel realsense

sudo apt update
sudo apt install -y \
    git cmake build-essential pkg-config \
    libusb-1.0-0-dev libudev-dev \
    libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev \
    libssl-dev

mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
sudo make install
sudo ldconfig

cd ../wrappers/python
python3 setup.py bdist_wheel

dist/pyrealsense2-2.56.5-cp310-cp310-linux_x86_64.whl

pip install dist/pyrealsense2-*.whl