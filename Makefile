PREFIX ?= $(HOME)/.local
LIB = $(DESTDIR)$(PREFIX)/lib/rnnoise-xdna
UNITDIR ?= $(PREFIX)/share/systemd/user
RN = build/rnnoise
LAYERS = denoise rnn pitch kiss_fft celt_lpc nnet nnet_default parse_lpcnet_weights rnnoise_tables rnnoise_data
CORE = src/bridge.c $(addprefix $(RN)/src/,$(addsuffix .c,$(LAYERS))) target/release/librnnoise_xdna.a
KERNEL = build/kernels/32x384x1280
CFLAGS += -O3 -march=x86-64-v3 -Wall -Wextra -Wno-unused-parameter -fno-lto
CPPFLAGS += -Isrc -I$(RN)/include -I$(RN)/src
LDLIBS += -Wl,--wrap=rnn_compute_linear_c -lm -ldl -lpthread

.PHONY: all check install
all: build/microphone $(KERNEL).bin $(KERNEL).xclbin

build/prepared: prepare.sh SHA256SUMS
	./prepare.sh
	touch $@

$(KERNEL).bin $(KERNEL).xclbin &: build/prepared kernel.sh
	./kernel.sh
	touch $(KERNEL).bin $(KERNEL).xclbin

target/release/librnnoise_xdna.a: Cargo.toml Cargo.lock src/lib.rs
	cargo build --locked --release

build/microphone: src/microphone.c src/bridge.h src/bridge.c build/prepared target/release/librnnoise_xdna.a Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(CORE) $(LDFLAGS) $(LDLIBS) $$(pkg-config --cflags --libs libpipewire-0.3) -o $@

build/check: tests/check.c src/bridge.h src/bridge.c build/prepared target/release/librnnoise_xdna.a Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(CORE) $(LDFLAGS) $(LDLIBS) -o $@

check: all build/check
	cd build && ./check

install: all
	install -Dm755 build/microphone $(LIB)/microphone
	install -Dm644 $(KERNEL).bin $(KERNEL).xclbin -t $(LIB)/kernels
	install -Dm644 NOTICE $(DESTDIR)$(PREFIX)/share/licenses/rnnoise-xdna/NOTICE
	install -Dm644 $(RN)/COPYING $(DESTDIR)$(PREFIX)/share/licenses/rnnoise-xdna/RNNoise
	sed 's|@PREFIX@|$(PREFIX)|g' rnnoise-xdna.service.in > build/rnnoise-xdna.service
	install -Dm644 build/rnnoise-xdna.service $(DESTDIR)$(UNITDIR)/rnnoise-xdna.service
