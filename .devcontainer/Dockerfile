ARG UBUNTU_VERSION="26.04"

FROM ubuntu:${UBUNTU_VERSION}

# gfortran keeps libopenmpi-dev from installing gfortran-16.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang-tidy \
        cmake \
        gdb \
        gfortran \
        git \
        libegl1 \
        libopenmpi-dev \
        ninja-build \
        openmpi-bin \
        python3-dev \
        python3-venv \
        zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

ARG P4EST_VERSION="2.8.8"

# With Debug p4est checks its assertions.
RUN git clone --depth 1 --branch v${P4EST_VERSION} --recurse-submodules https://github.com/cburstedde/p4est.git /tmp/p4est && \
    cmake -G Ninja -S /tmp/p4est -B /tmp/p4est/build \
        -DCMAKE_BUILD_TYPE=Debug \
        -DBUILD_SHARED_LIBS=ON \
        -DP4EST_BUILD_EXAMPLES=OFF \
        -DP4EST_BUILD_TESTING=OFF \
        -DSC_BUILD_EXAMPLES=OFF \
        -DSC_BUILD_TESTING=OFF \
        -DSC_ENABLE_MPI=ON && \
    cmake --build /tmp/p4est/build && \
    cmake --install /tmp/p4est/build && \
    rm -rf /tmp/p4est

# Plots are rendered without a display.
ENV PYVISTA_OFF_SCREEN=true VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow

# On Linux, the container gives this user the UID of the host user.
USER ubuntu
RUN python3 -m venv /home/ubuntu/venv
ENV PATH="/home/ubuntu/venv/bin:$PATH"
