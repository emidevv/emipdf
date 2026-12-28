# SPDX-License-Identifier: AGPL-3.0-or-later
MUPDF ?= ../mupdf
LIBDIR ?= $(MUPDF)/lib
CPPFLAGS += -D_POSIX_C_SOURCE=200809L -I$(MUPDF)/include
CFLAGS ?= -O3 -g -DNDEBUG
# gnu11 and not c11: MuPDF's headers choose the type of its jump buffers by
# this, and on macOS the size of its context depends on that type.
CFLAGS += -std=gnu11 -Wall -Wextra -Wshadow -Wstrict-prototypes -pthread -ffp-contract=off -fno-math-errno
ARCH ?= $(shell uname -m)
ifeq ($(ARCH),x86_64)
CFLAGS += -mavx2
endif
LDLIBS := $(LIBDIR)/libmupdf.a $(LIBDIR)/libmupdf-third.a -lm -pthread
SRC := $(addprefix src/, \
	main.c fallback.c memory.c pool.c flate.c filters.c lex.c lock.c file.c geometry.c path.c text.c program.c \
	installed.c codes.c type3.c color.c content.c stroke.c paint.c rect.c backdrop.c renderer.c dash.c clip.c \
	nest.c func.c calculator.c shade.c gradient.c sweep.c repeat.c periodic.c tile.c transparency.c strips.c mix.c \
	blend.c layer.c image.c album.c codec.c press.c samples.c points.c micro.c batch.c roll.c swarm.c layout.c \
	coverage.c bilevel.c jbig2.c jpx.c comb.c mesh.c rings.c)
# One source file is written by a program that runs while the renderer is built, see grid.c.
OBJ := $(SRC:src/%.c=build/%.o) build/device.o
HEADERS := $(wildcard src/*.h)

all: emipdf
emipdf: $(OBJ)
	$(CC) $(LDFLAGS) -o build/$@.next $^ $(LDLIBS)
	mv build/$@.next $@
build/%.o: src/%.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@
build/grid: src/grid.c build/memory.o src/engine.h src/press.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $< build/memory.o $(LDLIBS)
build/device.c: build/grid
	./build/grid > $@.next
	mv $@.next $@
build/device.o: build/device.c src/press.h
	$(CC) $(CPPFLAGS) -Isrc $(CFLAGS) -c $< -o $@
build:
	mkdir -p $@

ifeq ($(shell uname -s),Linux)
# Fixed executable layout keeps GCC ASan's shadow mapping independent
# of the kernel's address randomization for the test executable.
SAN_LDFLAGS ?= -no-pie
endif
# With the sanitizers GCC takes loop variables inside fz_try for ones that are read after longjmp. clang does not know the option.
SAN_FLAGS = $(if $(findstring clang,$(shell $(CC) --version)),,-Wno-clobbered) -O1 -fno-omit-frame-pointer -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all
asan: $(SRC) build/device.o $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAN_FLAGS) $(LDFLAGS) $(SAN_LDFLAGS) -o build/asan.next $(SRC) build/device.o $(LDLIBS)
	mv build/asan.next $@

clean:
	rm -rf build emipdf asan
-include $(OBJ:.o=.d)
.PHONY: all clean

include test/tests.mk

