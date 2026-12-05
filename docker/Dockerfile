# Thin Ubuntu 20.04 container for Isaac Sim 4.5.0 Standalone + Isaac Lab 2.1.0
# Matches host kernel 5.4 / Docker 19.03.14 default seccomp (GLIBC 2.31) and Isaac Sim 4.5.0 official Ubuntu 20.04 support
# Keeps Docker image footprint tiny (< 1.5 GB) while heavy binaries/assets stay on /mnt/nas/zhiweiw
FROM ubuntu:20.04-base

ARG http_proxy
ARG https_proxy
ARG HTTP_PROXY
ARG HTTPS_PROXY

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Shanghai \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility

# Normalize rootfs base permissions after docker import, switch to fast TUNA mirror, and retry cleanly
RUN chmod 755 / /etc /etc/apt /etc/apt/trusted.gpg.d /var /var/lib /var/cache /usr && \
    chmod 1777 /tmp /var/tmp && \
    chmod a+r /etc/apt/trusted.gpg.d/*.gpg && \
    sed -i 's|http://archive.ubuntu.com/ubuntu|http://mirrors.tuna.tsinghua.edu.cn/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' /etc/apt/sources.list && \
    apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
    ca-certificates \
    curl \
    wget \
    git \
    unzip \
    xz-utils \
    tzdata \
    build-essential \
    cmake \
    pkg-config \
    libvulkan1 \
    vulkan-tools \
    libgl1 \
    libglu1-mesa \
    libegl1 \
    libgles2 \
    libosmesa6 \
    libx11-6 \
    libxext6 \
    libxrandr2 \
    libxinerama1 \
    libxcursor1 \
    libxi6 \
    libxt6 \
    libsm6 \
    libice6 \
    libxrender1 \
    libxcb1 \
    libglib2.0-0 \
    libgomp1 \
    libatomic1 \
    libncurses5 \
    libtinfo5 \
    libssl1.1 \
    libffi7 \
    libasound2 \
    && rm -rf /var/lib/apt/lists/*

# Ensure NVIDIA Vulkan ICD json exists inside container for nvidia-container-runtime
RUN mkdir -p /etc/vulkan/icd.d && \
    printf '{\n  "file_format_version": "1.0.0",\n  "ICD": {\n    "library_path": "libGLX_nvidia.so.0",\n    "api_version": "1.3"\n  }\n}\n' \
    > /etc/vulkan/icd.d/nvidia_icd.json

# Create matching non-root user (zhiweiw 1012:1013) for clean NFS read/write ownership
ARG USER_UID=1012
ARG USER_GID=1013
RUN groupadd -g ${USER_GID} zhiweiw && \
    useradd -m -u ${USER_UID} -g ${USER_GID} -s /bin/bash zhiweiw

USER zhiweiw
WORKDIR /mnt/nas/zhiweiw/projects/embodied_sim
CMD ["/bin/bash"]
