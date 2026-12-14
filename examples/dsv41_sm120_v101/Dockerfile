# Both stages use the official image. A previous custom image is never referenced.
FROM lmsysorg/sglang@sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e AS v101_dependencies
COPY examples/dsv41_sm120_v101/ /opt/dsv41-v101/
RUN python3 /opt/dsv41-v101/install_compiler.py --archive /opt/dsv41-v101/vendor_compiler/dsv41_v101_triton371_cp312_linux_x86_64.tar.gz
RUN rm -r /opt/dsv41-v101/vendor_compiler
FROM lmsysorg/sglang@sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e
COPY --from=v101_dependencies /opt/dsv41-triton371 /opt/dsv41-triton371
COPY --from=v101_dependencies /opt/dsv41-v101/ /opt/dsv41-v101/
COPY --from=v101_dependencies /opt/dsv41-v101/payload/runtime/ /opt/dsv41-v101/runtime/
COPY python/sglang/ /sgl-workspace/sglang/python/sglang/
ENV PYTHONPATH=/opt/dsv41-triton371:/sgl-workspace/sglang/python
ENV TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas
RUN python3 /opt/dsv41-v101/install_flashinfer_overlay.py
RUN python3 /opt/dsv41-v101/verify_sources.py --installed
LABEL com.dsv41.release="V101"
LABEL com.dsv41.source_base="baa9befa381511cd4d56f83980951e5a45fffc6d"
LABEL com.dsv41.standalone_build="true"
LABEL org.opencontainers.image.version="V101-standalone-20261027"
WORKDIR /opt/dsv41-v101
ENTRYPOINT ["python3"]
