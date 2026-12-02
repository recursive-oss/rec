.PHONY: test test-cli test-engine test-cuda

# The pinned OpenCode client is published for Apple Silicon only.
ifeq ($(shell uname -sm),Darwin arm64)
test: test-cli test-engine test-cuda
CLIENTS = opencode pi
else
test: test-cli test-cuda
CLIENTS = pi
endif

test-cli:
	go test -race ./...
	go vet ./...
	node --test tests/pi_extension_test.mjs tests/pi_logo_test.mjs
	bash -n install.sh
	python3 -m py_compile packaging/*.py tests/*.py tests/data/*.py
	go build -o .build/rec ./cli
	python3 tests/launch_client_test.py .build/rec $(CLIENTS)
	python3 tests/installer_test.py
	python3 tests/package_test.py
	PYTHONPATH=common/src python3 -m unittest discover -s common/tests -v

PYTHON_ROOT = $(shell uv python dir)/cpython-3.12.12-macos-aarch64-none

test-engine:
	cd engine && uv venv --allow-existing --python 3.12 && uv pip install ../common '.[validation]'
	cd engine && .venv/bin/pytest -v -rs
	uv python install 3.12.12
	rm -rf .build/bundle-mlx .build/smoke
	$(PYTHON_ROOT)/bin/python3.12 packaging/build-mlx-runtime.py --python-root $(PYTHON_ROOT) --output .build/bundle-mlx
	python3 tests/build_smoke_runtime.py --runtime .build/bundle-mlx --output .build/smoke
	python3 packaging/package.py --runtime-dir .build/smoke/runtime --manifest .build/smoke/smoke-mlx.json --output .build/rec-smoke
	python3 tests/smoke_test.py .build/rec-smoke
	go build -o .build/rec ./cli
	python3 tests/protocol_test.py .build/bundle-mlx/python/bin/python3.12 .build/rec

test-cuda:
	PYTHONPATH=common/src:cuda/src python3 -m unittest discover -s cuda/tests -v
