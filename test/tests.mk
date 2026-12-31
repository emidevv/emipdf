# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of the Makefile: the test programs and what runs them.
PYTHON ?= python3

# Without MuPDF's pages: what our own code cannot draw is an error.
build/native: src/main.c $(filter-out build/main.o,$(OBJ)) $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -DEMIPDF_NATIVE_ONLY $(LDFLAGS) -o $@ src/main.c $(filter-out build/main.o,$(OBJ)) $(LDLIBS)

# With the fonts that a test installs, and with less time for a page.
APART := src/main.c src/installed.c
build/trial: $(APART) $(OBJ) $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -DEMIPDF_FONTS='"build/fonts"' -DEMIPDF_TIMEOUT_SECONDS=2 $(LDFLAGS) -o $@ $(APART) \
		$(filter-out $(APART:src/%.c=build/%.o),$(OBJ)) $(LDLIBS)

# Without the shorter ways that have a switch, or without one of them: make build/slow DISABLE=NO_BOX
# test/compare.py draws files with it and with the normal program and compares the pictures.
DISABLE ?= SCALAR NO_FUNCTION_PREFIX NO_RESOURCE_INDEX NO_FORM_INDEX NO_FONT_RUNS NO_PARALLEL_FLATE NO_CACHE NO_BOX \
	NO_RECT_STACK NO_LAYOUT NO_STRIP NO_PREFIX NO_GLYPH_CDF NO_SIMPLE_POLYGON NO_DASH_LIMIT NO_TILE_CACHE NO_TILE_INDEX \
	NO_PERIOD_PREFIX NO_REPEAT_SUM NO_MIP_CACHE NO_GROUP_CROP NO_XREF_VIEW NO_SPINE NO_SHORT_WAVELETS NO_HERD
build/slow: $(SRC) build/device.o $(HEADERS) Makefile FORCE | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(addprefix -DEMIPDF_,$(DISABLE)) $(LDFLAGS) -o $@.next $(SRC) build/device.o $(LDLIBS)
	mv $@.next $@
FORCE:
.PHONY: FORCE

# Tests of single parts. check-NAME builds test/NAME.c with the objects that it needs and
# runs it. The third word is for the test, the fourth is the program that runs it.
READER := file lock filters lex flate pool memory
SHAPES := stroke geometry path lex pool memory
define program
build/test-$(1): test/$(1).c $(HEADERS) $(patsubst %,build/%.o,$(2)) | build
	$$(CC) $$(CPPFLAGS) -Isrc $$(CFLAGS) $$(LDFLAGS) -o $$@ $$< $$(filter %.o,$$^) $$(LDLIBS)
check-$(1): build/test-$(1)
	$(4) ./$$< $(3)
.PHONY: check-$(1)
endef
define part
$(call program,$(1),$(2),$(3),$(4))
check-all: check-$(1)
endef
$(eval $(call part,area,coverage paint rect $(SHAPES)))
$(eval $(call part,backdrop,backdrop paint coverage rect $(SHAPES)))
$(eval $(call part,batch,batch micro layout coverage text installed program codes type3 geometry path $(READER)))
$(eval $(call part,blocks,flate pool memory,1 8))
$(eval $(call part,blend,blend clip points paint coverage rect stroke shade gradient calculator func geometry path $(READER)))
$(eval $(call part,calculator,calculator func $(READER)))
$(eval $(call part,color,color gradient calculator func $(READER)))
$(eval $(call part,core,pool memory))
$(eval $(call part,dash,dash paint coverage rect $(SHAPES)))
$(eval $(call part,decimal))
$(eval $(call part,dots,points geometry path lex pool memory))
$(eval $(call part,filters,filters pool memory))
$(eval $(call part,flate,flate pool memory,,$(PYTHON) test/flate.py))
$(eval $(call part,func,func calculator $(READER)))
$(eval $(call part,gradient,gradient calculator func press device $(READER)))
$(eval $(call part,jbig2_paths,pool memory,3000 1 2))
$(eval $(call part,jpx_paths,jpx pool memory,1000 1 2))
$(eval $(call part,layout,layout lex memory))
$(eval $(call part,lex,lex memory))
$(eval $(call part,micro,micro coverage geometry path lex pool memory))
$(eval $(call part,mix,mix))
$(eval $(call part,press,device gradient calculator func $(READER)))
$(eval $(call part,rect,rect geometry path lex pool memory))
$(eval $(call part,region,shade gradient calculator func geometry path $(READER)))
$(eval $(call part,rows,flate pool memory))
$(eval $(call part,samples,samples geometry path $(READER)))
$(eval $(call part,stroke,$(SHAPES)))
$(eval $(call part,type3,type3 geometry path lex pool memory))
.PHONY: check-all
# This test leaves out the renderer, whose functions batch.c takes for absent then. Apple's linker has to be told.
comma := ,
build/test-batch: LDFLAGS += $(if $(findstring Darwin,$(shell uname -s)),-Wl$(comma)-undefined$(comma)dynamic_lookup)

# The arena's JBIG2 streams: make check-jbig2 STREAMS=folder
$(eval $(call program,jbig2,jbig2 pool memory,$$(STREAMS)))
# JPEG 2000 files beside the library's decoder: make check-jpx JPX="folder/*.jp2"
$(eval $(call program,jpx,$(filter-out main fallback,$(SRC:src/%.c=%)) device,$$(JPX)))

check-render: build/native
	@set -e; for case in again alpha astral_cmaps notdef_cmaps annotations appearances around blend_variants brushes chains clip_fill clips color_glyph \
	    combined company cones content_edges crowd crowds cutouts damaged dash_lists dashes deep default_spaces dense direct_fonts enlarged \
	    entries fine_cells functions glyphs groups heaps held images interrupt jpeg_colors jpeg_scans knockout_objects knockout_text large layers \
	    levels lines long_clips marks mesh mixed_tiles opacity_samples overwritten packings page_values polygon_coverage preferences process_ink program_variants \
	    repainted repeat revisions rewritings rims shadings specks stacks straight_rules surplus tables text_modes tolerance \
	    trees vast veils wavelets wrapped; do $(PYTHON) -B test/$$case.py build/native; done
	$(PYTHON) -B test/clip_fill.py build/native --frames
	$(PYTHON) -B test/many.py build/native 20000
# Pages that go to MuPDF.
check-nested: emipdf build/trial
	$(PYTHON) -B test/nested.py ./emipdf
	$(PYTHON) -B test/refused.py ./emipdf
	$(PYTHON) -B test/far.py ./emipdf
	$(PYTHON) -B test/installed.py build/trial build/fonts
	$(PYTHON) -B test/unreadable.py ./emipdf
	$(PYTHON) -B test/limits.py build/trial
# Small files that ask for a lot. Each has to end in time with a picture or an error.
check-attack: emipdf
	$(PYTHON) -B test/attack/run.py ./emipdf
# Pictures and widths at many sizes. Needs numpy.
check-pictures: build/native
	$(PYTHON) -B test/pictures.py build/native
	$(PYTHON) -B test/scales.py build/native
.PHONY: check-render check-nested check-attack check-pictures
