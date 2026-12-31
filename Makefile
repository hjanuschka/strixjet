HIPCC = /opt/rocm/bin/hipcc
ARCH  = gfx1151

.PHONY: all build build-hip build-rust run docker clean

all: build

build: build-hip build-rust

build-hip: csrc/libstrixjet_engine.so

csrc/libstrixjet_engine.so: csrc/engine.hip csrc/kernels.hip csrc/strix_format.hpp csrc/safetensors_reader.hpp csrc/gguf_reader.hpp
	$(HIPCC) -O3 --offload-arch=$(ARCH) -shared -fPIC csrc/engine.hip -o $@

build-rust:
	cd server && cargo build --release

run: build
	./server/target/release/strixjet-server serve --port $${STRIXJET_API_PORT:-8731}

docker:
	docker build -t strixjet:latest .

clean:
	rm -f csrc/libstrixjet_engine.so
	cd server && cargo clean
