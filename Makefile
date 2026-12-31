# siri-ru: build, test, benchmark, and make the distributions.
#
#   make               build the release binary, target/release/siri-ru
#   make voice         assets/voice: Siri's Russian voice, copied from the macOS system assets
#                      (Apple's, so it is not in the repository; README.md).  Once, before
#                      anything but the build: the tests, the bench and the distributions
#                      all need it
#   make test          the tests (cargo test --release): the front-end, the stress files, the
#                      binary, and the rendering of the Russian text against the recording of
#                      Apple's `say` in tests/data/original.wav
#   make tests         make test, then a WAV of every text in assets/texts/, in outputs/
#   make bench         how fast the engine is (benches/synthesis.rs)
#   make dist          the three distributions below, with a zip next to each
#   make dist-macos    dist/macos-arm64/: the arm64 binary and assets/
#   make dist-windows  dist/windows-x64/: the x64 binary, assets/, russian.txt and the .bat
#                      files (generate, server, benchmark)
#   make dist-linux    dist/linux-x64/ and dist/linux-arm64/: the Linux binaries, assets/,
#                      russian.txt and the .sh files (generate, server, benchmark)
#   make stress-dict   assets/stress-ru.txt (downloads two dictionaries; README.md)
#   make python         the Python engine: python/.venv with its dependencies (python-venv), and
#                      dist/python/ with the package, assets/ and the install/serve scripts, zipped
#                      (python/README.md).  The Rust engine's twin: the same voice, phonemes and
#                      server; it needs a Python venv instead of a compiler
#   make python-test    the Python engine's tests, in python/.venv (the front-end, the lists, the
#                      command line, the server, the rendering against Apple's recording, and
#                      the parity with the Rust binary: the same phonemes, durations, lengths)
#   make python-samples a WAV of every text in assets/texts/ from the Python engine, in outputs/python/
#   make python-bench   how fast the Python engine is, beside the Rust one
#   make python-serve   the Python speech server on 127.0.0.1:9000
#   make python-clean   python/.venv and the caches
#   make launchctl-install   the speech server as a launchd agent on the Mac: builds, writes
#                      ~/Library/LaunchAgents/io.github.kirbyaj.siri-ru.plist for this
#                      repository's target/release/siri-ru, and starts it at 0.0.0.0:9001 -
#                      every machine on the network (LAUNCHD_BIND, LAUNCHD_PORT,
#                      LAUNCHD_THREADS change that)
#   make launchctl-start | stop | restart | status | logs | uninstall   manage that agent
#   make clean
#
# siri-ru is built for macOS arm64, Windows x64 and Linux x64 and arm64.  The cross-builds
# need, once,
#   rustup target add x86_64-pc-windows-gnu     # the Windows target's standard library
#   brew install mingw-w64                      # its linker and runtime
#   rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl
#   brew install zig cargo-zigbuild             # the Linux targets: linked with Zig's musl, so
#                                                # the binary is static and needs nothing there

CARGO ?= cargo
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)
MACOS_TARGET := aarch64-apple-darwin
WINDOWS_TARGET := x86_64-pc-windows-gnu
LINUX_X64_TARGET := x86_64-unknown-linux-musl
LINUX_ARM64_TARGET := aarch64-unknown-linux-musl
# the Linux build: cargo build, with Zig as the linker
ZIGBUILD ?= cargo zigbuild
DIST := dist
OUT := outputs
BIN := target/release/siri-ru
# what a distribution cannot run without
REQUIRED := assets/voice assets/stress-ru.txt assets/stress-ru-overrides.txt assets/hard-e-ru.txt assets/e-to-yo-ru-overrides.txt
TEXTS := $(wildcard assets/texts/*.txt)
LINUX_SCRIPTS := assets/linux/server.sh assets/linux/generate.sh assets/linux/benchmark.sh
# the voice is Apple's and not in the repository; `make voice` puts it here
NEED_VOICE := @[ -f assets/voice/symmap.json ] || { echo "assets/voice is missing: make voice first (README.md)"; exit 1; }
# The speech server as a launchd agent (macOS).  The agent runs this repository's own build,
# target/release/siri-ru, with this repository's assets/, and logs to ~/Library/Logs/siri-ru/.
# The plist is written by make from these: change them, not the file.
LAUNCHD_LABEL := io.github.kirbyaj.siri-ru
LAUNCHD_PLIST := $(HOME)/Library/LaunchAgents/$(LAUNCHD_LABEL).plist
LAUNCHD_DOMAIN = gui/$(shell id -u)
LAUNCHD_SERVICE := $(LAUNCHD_DOMAIN)/$(LAUNCHD_LABEL)
LAUNCHD_LOGDIR := $(HOME)/Library/Logs/siri-ru
LAUNCHD_BIN ?= $(abspath $(BIN))
LAUNCHD_ASSETS ?= $(abspath assets)
LAUNCHD_BIND ?= 0.0.0.0
LAUNCHD_PORT ?= 9001
LAUNCHD_THREADS ?=
# The Python engine (python/): its venv in the repository, and the distribution.  The newest
# Python 3 on the machine is taken (3.9 or newer will do); PYTHON=... chooses another.
PYTHON ?= $(shell for p in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do command -v $$p >/dev/null 2>&1 && { echo $$p; break; }; done)
PYVENV := python/.venv
PY := $(PYVENV)/bin/python
PYDIST := $(DIST)/python

.PHONY: all build voice test tests samples bench dist dist-macos dist-windows dist-linux dist-linux-x64 \
	dist-linux-arm64 stress-dict launchctl-plist launchctl-install launchctl-uninstall launchctl-start \
	launchctl-stop launchctl-restart launchctl-status launchctl-logs clean python python-venv python-dist \
	python-test python-samples python-bench python-serve python-clean

all: build

build:
	$(CARGO) build --release

voice:
	tools/fetch-voice.sh

test:
	$(NEED_VOICE)
	$(CARGO) test --release

tests: test samples

samples: build
	$(NEED_VOICE)
	mkdir -p $(OUT)
	for t in $(TEXTS); do $(BIN) -i "$$t" -o "$(OUT)/$$(basename "$${t%.txt}").wav"; done
	@echo "The sample WAVs are in $(OUT)/"

bench: build
	$(NEED_VOICE)
	$(CARGO) bench --bench synthesis

dist: dist-macos dist-windows dist-linux

dist-macos:
	$(NEED_VOICE)
	$(CARGO) build --release --target $(MACOS_TARGET)
	rm -rf $(DIST)/macos-arm64
	mkdir -p $(DIST)/macos-arm64/assets
	cp target/$(MACOS_TARGET)/release/siri-ru $(DIST)/macos-arm64/
	cp -R $(REQUIRED) $(DIST)/macos-arm64/assets/
	find $(DIST)/macos-arm64 -name .DS_Store -delete
	rm -f $(DIST)/siri-ru-$(VERSION)-macos-arm64.zip
	cd $(DIST) && zip -qr -X siri-ru-$(VERSION)-macos-arm64.zip macos-arm64
	@echo "Built $(DIST)/siri-ru-$(VERSION)-macos-arm64.zip ($$(du -h $(DIST)/siri-ru-$(VERSION)-macos-arm64.zip | cut -f1))"

dist-windows:
	$(NEED_VOICE)
	@rustup target list --installed | grep -q '^$(WINDOWS_TARGET)$$' || { echo "rustup target add $(WINDOWS_TARGET)"; exit 1; }
	@command -v x86_64-w64-mingw32-gcc >/dev/null || { echo "brew install mingw-w64"; exit 1; }
	$(CARGO) build --release --target $(WINDOWS_TARGET)
	rm -rf $(DIST)/windows-x64
	mkdir -p $(DIST)/windows-x64/assets
	cp target/$(WINDOWS_TARGET)/release/siri-ru.exe $(DIST)/windows-x64/
	cp -R $(REQUIRED) $(DIST)/windows-x64/assets/
	cp assets/windows/server.bat assets/windows/generate.bat assets/windows/benchmark.bat assets/windows/benchmark.ps1 $(DIST)/windows-x64/
	cp assets/texts/russian.txt $(DIST)/windows-x64/russian.txt
	find $(DIST)/windows-x64 -name .DS_Store -delete
	rm -f $(DIST)/siri-ru-$(VERSION)-windows-x64.zip
	cd $(DIST) && zip -qr -X siri-ru-$(VERSION)-windows-x64.zip windows-x64
	@echo "Built $(DIST)/siri-ru-$(VERSION)-windows-x64.zip ($$(du -h $(DIST)/siri-ru-$(VERSION)-windows-x64.zip | cut -f1))"

# $(call linux_dist,<target>,<folder>): the Linux distribution for one architecture.  The
# binary is static, so the same one runs on every Linux of that architecture.
define linux_dist
	$(NEED_VOICE)
	@rustup target list --installed | grep -q '^$(1)$$' || { echo "rustup target add $(1)"; exit 1; }
	@command -v cargo-zigbuild >/dev/null && command -v zig >/dev/null || { echo "brew install zig cargo-zigbuild"; exit 1; }
	$(ZIGBUILD) --release --target $(1)
	rm -rf $(DIST)/$(2)
	mkdir -p $(DIST)/$(2)/assets
	cp target/$(1)/release/siri-ru $(DIST)/$(2)/
	cp -R $(REQUIRED) $(DIST)/$(2)/assets/
	cp $(LINUX_SCRIPTS) $(DIST)/$(2)/
	cp assets/texts/russian.txt $(DIST)/$(2)/russian.txt
	find $(DIST)/$(2) -name .DS_Store -delete
	rm -f $(DIST)/siri-ru-$(VERSION)-$(2).zip
	cd $(DIST) && zip -qr -X siri-ru-$(VERSION)-$(2).zip $(2)
	@echo "Built $(DIST)/siri-ru-$(VERSION)-$(2).zip ($$(du -h $(DIST)/siri-ru-$(VERSION)-$(2).zip | cut -f1))"
endef

dist-linux: dist-linux-x64 dist-linux-arm64

dist-linux-x64:
	$(call linux_dist,$(LINUX_X64_TARGET),linux-x64)

dist-linux-arm64:
	$(call linux_dist,$(LINUX_ARM64_TARGET),linux-arm64)

stress-dict:
	python3 tools/build-stress-dict.py


# The Python engine.  `make python-venv` makes python/.venv and installs the engine into it
# (editable, with the server's dependencies), then speaks a phrase as a self-test.  `make
# python-dist` is what is published: the package next to assets/ and the scripts that
# install and run it, as the other distributions are the binary next to assets/.
$(PYVENV)/bin/python:
	$(PYTHON) -m venv $(PYVENV)
	$(PYVENV)/bin/pip install --quiet --disable-pip-version-check --upgrade pip setuptools wheel
	$(PYVENV)/bin/pip install --quiet --disable-pip-version-check -e "$(CURDIR)/python[server]"

python: python-dist

python-venv: $(PYVENV)/bin/python
	$(NEED_VOICE)
	$(PY) -m siri_ru --frames "Привет, мир!" 2>&1 | tail -n 1

python-dist:
	$(NEED_VOICE)
	rm -rf $(PYDIST)
	mkdir -p $(PYDIST)/assets
	cp -R python/siri_ru $(PYDIST)/
	cp python/requirements.txt python/README.md $(PYDIST)/
	cp -R python/scripts $(PYDIST)/scripts
	cp -R $(REQUIRED) $(PYDIST)/assets/
	cp assets/texts/russian.txt $(PYDIST)/russian.txt
	find $(PYDIST) -name .DS_Store -delete
	find $(PYDIST) -name __pycache__ -type d -prune -exec rm -rf {} +
	find $(PYDIST) -name '*.pyc' -delete
	rm -f $(DIST)/siri-ru-$(VERSION)-python.zip
	cd $(DIST) && zip -qr -X siri-ru-$(VERSION)-python.zip python
	@echo "Built $(DIST)/siri-ru-$(VERSION)-python.zip ($$(du -h $(DIST)/siri-ru-$(VERSION)-python.zip | cut -f1)): python/scripts/install.sh in it makes the venv"

python-test: $(PYVENV)/bin/python
	$(NEED_VOICE)
	SIRI_RU_PARITY=1 $(PY) -m unittest discover -s python/tests

python-samples: $(PYVENV)/bin/python
	$(NEED_VOICE)
	mkdir -p $(OUT)/python
	for t in $(TEXTS); do $(PY) -m siri_ru -i "$$t" -o "$(OUT)/python/$$(basename "$${t%.txt}").wav"; done
	@echo "The sample WAVs of the Python engine are in $(OUT)/python/"

python-bench: $(PYVENV)/bin/python
	$(NEED_VOICE)
	SIRI_RU_RUST=1 $(PY) python/benches/synthesis.py

python-serve: $(PYVENV)/bin/python
	$(NEED_VOICE)
	$(PY) -m siri_ru --bind 127.0.0.1 --port 9000

python-clean:
	rm -rf $(PYVENV) python/siri_ru.egg-info
	find python -name __pycache__ -type d -prune -exec rm -rf {} +


# The agent's plist.  RunAtLoad and KeepAlive: launchd starts the agent when it is loaded and
# again whenever it stops; it starts again at every login until it is booted out.  The file is
# written by one shell (make 3.81, the Mac's, runs every recipe line in a shell of its own and
# splits a variable's newlines into lines too), hence the one continued line of printfs.
launchctl-plist:
	$(NEED_VOICE)
	mkdir -p $(LAUNCHD_LOGDIR) $(dir $(LAUNCHD_PLIST))
	@{ printf '%s\n' '<?xml version="1.0" encoding="UTF-8"?>'; \
	printf '%s\n' '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">'; \
	printf '%s\n' '<plist version="1.0">' '<dict>' '  <key>Label</key>' '  <string>$(LAUNCHD_LABEL)</string>'; \
	printf '%s\n' '  <key>ProgramArguments</key>' '  <array>' '    <string>$(LAUNCHD_BIN)</string>'; \
	printf '%s\n' '    <string>--bind</string>' '    <string>$(LAUNCHD_BIND)</string>' '    <string>--port</string>' '    <string>$(LAUNCHD_PORT)</string>'; \
	$(if $(LAUNCHD_THREADS),printf '%s\n' '    <string>--threads</string>' '    <string>$(LAUNCHD_THREADS)</string>';,) \
	printf '%s\n' '  </array>' '  <key>EnvironmentVariables</key>' '  <dict>' '    <key>SIRI_RU_ASSETS</key>' '    <string>$(LAUNCHD_ASSETS)</string>' '  </dict>'; \
	printf '%s\n' '  <key>RunAtLoad</key>' '  <true/>' '  <key>KeepAlive</key>' '  <true/>' '  <key>StandardOutPath</key>' '  <string>$(LAUNCHD_LOGDIR)/server.log</string>' '  <key>StandardErrorPath</key>' '  <string>$(LAUNCHD_LOGDIR)/server.err</string>' '</dict>' '</plist>'; \
	} > $(LAUNCHD_PLIST)
	plutil -lint $(LAUNCHD_PLIST)

# bootout is asynchronous: bootstrap right after it fails while the old instance is still
# going, so wait until launchd no longer knows the service (up to 5 s) before loading it anew
launchctl-install: build launchctl-plist
	-launchctl bootout $(LAUNCHD_SERVICE) 2>/dev/null; for i in $$(seq 20); do launchctl print $(LAUNCHD_SERVICE) >/dev/null 2>&1 || break; sleep 0.25; done
	launchctl bootstrap $(LAUNCHD_DOMAIN) $(LAUNCHD_PLIST)
	@echo "Installed $(LAUNCHD_PLIST): $(LAUNCHD_BIN) serves on $(LAUNCHD_BIND):$(LAUNCHD_PORT), and starts again at login.  make launchctl-status"

launchctl-uninstall:
	-launchctl bootout $(LAUNCHD_SERVICE) 2>/dev/null
	rm -f $(LAUNCHD_PLIST)
	@echo "Removed $(LAUNCHD_PLIST); the logs stay in $(LAUNCHD_LOGDIR)"

launchctl-start:
	@test -f $(LAUNCHD_PLIST) || { echo "$(LAUNCHD_PLIST) does not exist: make launchctl-install first"; exit 1; }
	$(NEED_VOICE)
	@launchctl print $(LAUNCHD_SERVICE) >/dev/null 2>&1 && launchctl kickstart $(LAUNCHD_SERVICE) || launchctl bootstrap $(LAUNCHD_DOMAIN) $(LAUNCHD_PLIST)
	@echo "Started.  make launchctl-status"

launchctl-stop:
	launchctl bootout $(LAUNCHD_SERVICE)
	@echo "Stopped for this session.  The plist stays, so the agent starts again at login: make launchctl-uninstall removes it."

launchctl-restart:
	@launchctl print $(LAUNCHD_SERVICE) >/dev/null 2>&1 || { echo "$(LAUNCHD_LABEL) is not loaded: make launchctl-start"; exit 1; }
	launchctl kickstart -k $(LAUNCHD_SERVICE)
	@echo "Restarted.  make launchctl-status"

# what launchd knows about the agent, then whether the server answers; the port is read
# back from the plist, so a custom LAUNCHD_PORT needs not be repeated here
launchctl-status:
	@launchctl print $(LAUNCHD_SERVICE) 2>/dev/null | grep -E "^[[:space:]](state|pid|last exit code) =" || echo "$(LAUNCHD_LABEL): not loaded (make launchctl-start)"
	@port=$$(plutil -extract ProgramArguments json -o - $(LAUNCHD_PLIST) 2>/dev/null | sed -nE 's/.*"--port", *"([0-9]+)".*/\1/p'); port=$${port:-$(LAUNCHD_PORT)}; printf 'http://127.0.0.1:%s/v1/models -> ' "$$port"; curl -s -m 3 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:$$port/v1/models" || echo "no answer"

launchctl-logs:
	@tail -n 50 $(LAUNCHD_LOGDIR)/server.log $(LAUNCHD_LOGDIR)/server.err 2>/dev/null || echo "no logs yet in $(LAUNCHD_LOGDIR)"

clean:
	$(CARGO) clean
	rm -rf $(DIST)
