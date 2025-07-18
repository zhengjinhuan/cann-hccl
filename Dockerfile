# NOTE: Building this image requires docker version >= 18.0

ARG TARGETPLATFORM=linux/arm64
ARG BASE_IMAGE=ubuntu:22.04
ARG PYTHON_VERSION=3.10

# 阶段 1：安装依赖
FROM ${BASE_IMAGE} AS base

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        apt-transport-https \
        ca-certificates \
        build-essential \
        bash \
        curl \
        git \
        wget \
        gcc \
        g++ \
        make \
        cmake \
        zlib1g \
        openssl \
        unzip \
        pciutils \
        net-tools \
        gfortran \
        patchelf \
        libblas3 \
        libblas-dev \
        libssl-dev \
        zlib1g-dev \
        libncurses5-dev \
        libbz2-dev \
        libreadline-dev \
        libsqlite3-dev \
        libffi-dev \
        libnss3-dev \
        libgdbm-dev \
        liblzma-dev \
        libev-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /var/tmp/* \
    && rm -rf /tmp/*

# 阶段 2：安装 Conda
FROM base AS conda-installer

ARG TARGETPLATFORM
ARG PYTHON_VERSION

RUN case ${TARGETPLATFORM} in \
         "linux/arm64")  ARCH=aarch64  ;; \
         *)              ARCH=x86_64   ;; \
    esac && \
    curl -fsSL -o /tmp/miniconda.sh -O "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-${ARCH}.sh"

RUN chmod +x /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm /tmp/miniconda.sh && \
    /opt/conda/bin/conda install -y python=${PYTHON_VERSION} && \
    /opt/conda/bin/conda clean -ya

# 阶段 3：安装 CANN 8.2.RC1.alpha003
FROM conda-installer AS cann-installer

ARG TARGETPLATFORM
ENV PATH=/opt/conda/bin:${PATH}

RUN pip install --no-cache-dir -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple \
        attrs cython numpy==1.24.0 decorator sympy cffi pyyaml pathlib2 \
        psutil protobuf==3.20 scipy requests absl-py

RUN case ${TARGETPLATFORM} in \
         "linux/arm64")  ARCH=aarch64  ;; \
         *)              ARCH=x86_64   ;; \
    esac && \
    CANN_TOOLKIT_URL="https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/Milan-ASL/Milan-ASL%20V100R001C22B800TP052/Ascend-cann-toolkit_8.2.RC1.alpha003_linux-${ARCH}.run" && \
    curl -fsSL -o /tmp/Ascend-cann-toolkit.run -O "${CANN_TOOLKIT_URL}" && \
    CANN_COMMUNITY_SDK_URL="https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/Milan-ASL/Milan-ASL%20V100R001C22B800TP052/Ascend-cann-communitysdk_8.2.RC1.alpha003_linux-${ARCH}.run" && \
    curl -fsSL -o /tmp/Ascend-cann-communitysdk.run -O "${CANN_COMMUNITY_SDK_URL}"

# 安装 CANN Toolkit
RUN chmod +x /tmp/Ascend-cann-toolkit.run && \
    /tmp/Ascend-cann-toolkit.run --quiet --install && \
    rm /tmp/Ascend-cann-toolkit.run

# 安装 Community SDK 
RUN chmod +x /tmp/Ascend-cann-communitysdk.run && \
    /tmp/Ascend-cann-communitysdk.run --quiet --full && \
    rm /tmp/Ascend-cann-communitysdk.run

# 阶段 4：下载 HCCL 仓库及其依赖
FROM cann-installer AS hccl-installer

WORKDIR /workspace

RUN curl -fsSL -o /tmp/include.zip -O https://github.com/nlohmann/json/releases/download/v3.11.2/include.zip && \
    unzip -d /workspace/nlohmann_json /tmp/include.zip && \
    rm /tmp/include.zip

# 安装 MPI
RUN curl -fsSL -o /tmp/mpich.tar.gz -O https://www.mpich.org/static/downloads/3.2.1/mpich-3.2.1.tar.gz && \
    tar -zxf /tmp/mpich.tar.gz -C /workspace && \
    cd /workspace/mpich-3.2.1 && \
    ./configure --disable-fortran --prefix=/workspace/mpich --with-device=ch3:nemesis && \
    make && make install && \
    rm -r /workspace/mpich-3.2.1 && \
    rm /tmp/mpich.tar.gz

# 设置环境变量
RUN \
    # Conda 环境变量
    echo 'export PATH=/opt/conda/bin:${PATH}' >> /root/.bashrc && \
    # NPU 驱动环境变量
    echo 'export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH}' >> /root/.bashrc && \
    echo 'export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH}' >> /root/.bashrc && \
    # CANN Toolkit 环境变量
    echo 'source /usr/local/Ascend/ascend-toolkit/set_env.sh' >> /root/.bashrc && \
    # MPICH 环境变量
    echo 'export PATH=/workspace/mpich/bin:${PATH}' >> /root/.bashrc && \
    echo 'export LD_LIBRARY_PATH=/workspace/mpich/lib:${LD_LIBRARY_PATH}' >> /root/.bashrc

# 阶段 5：安装 SSH
FROM base AS ssh-installer

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        openssh-server

# SSH 配置
RUN echo "PasswordAuthentication yes" >> /etc/ssh/sshd_config && \
    echo "PermitRootLogin yes" >> /etc/ssh/sshd_config && \
    echo "PermitUserEnvironment yes" >> /etc/ssh/sshd_config && \
    echo "ClientAliveInterval 60" >> /etc/ssh/sshd_config && \
    echo "ClientAliveCountMax 3" >> /etc/ssh/sshd_config

# SSH 启动脚本
RUN echo '#!/bin/bash' > /start.sh && \
    echo 'if [ -n "${ROOT_PASSWD}" ]; then' >> /start.sh && \
    echo '  echo "root:${ROOT_PASSWD}" | chpasswd' >> /start.sh && \
    echo 'fi' >> /start.sh && \
    echo 'mkdir -p /var/run/sshd' >> /start.sh && \
    echo 'ssh-keygen -A' >> /start.sh && \
    echo '/usr/sbin/sshd -D -e' >> /start.sh && \
    chmod +x /start.sh

# 最终阶段：安装运行所需依赖，复制前面阶段结果
FROM ${BASE_IMAGE} AS official

ENV ROOT_PASSWD=change_me

SHELL [ "/bin/bash", "-c" ]

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y \
        apt-transport-https \
        ca-certificates \
        bash \
        libc6 \
        libsqlite3-dev \
        git \
        gcc \
        g++ \
        gdb \
        make \
        cmake \
        file \
        vim \
        netcat \
        curl \
        wget \
        openssh-server \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /var/tmp/* \
    && rm -rf /tmp/*

COPY --from=cann-installer /opt/conda /opt/conda
COPY --from=cann-installer /etc/Ascend /etc/Ascend
COPY --from=cann-installer /usr/local/Ascend /usr/local/Ascend
COPY --from=hccl-installer /root/.bashrc /root/.bashrc
COPY --from=hccl-installer /workspace /workspace
COPY --from=ssh-installer /etc/ssh/sshd_config /etc/ssh/sshd_config
COPY --from=ssh-installer /start.sh /start.sh

EXPOSE 22

WORKDIR /workspace

CMD [ "/start.sh" ]
