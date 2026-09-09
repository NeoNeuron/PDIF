# define compiler and path of libs
# macOS (Darwin) needs explicit paths for Homebrew's libomp/eigen/boost, since
# none of them sit on the compiler's default search path the way apt's do on
# Linux. MSYS2/MinGW-w64 on Windows reports a MINGW64_NT-* uname; its pacman
# packages land on the default search path like apt's do, but its boost
# package names the library with a "-mt" (multi-threaded) suffix instead of
# the plain name Ubuntu/Homebrew use.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    OMPFLAGS   = -Xpreprocessor -fopenmp -I$(shell brew --prefix libomp)/include
    OMPLIBS    = -L$(shell brew --prefix libomp)/lib -lomp
    EIGENFLAGS = -I$(shell brew --prefix eigen)/include
    BOOSTFLAGS = -I$(shell brew --prefix boost)/include
    BOOSTLIBS  = -L$(shell brew --prefix boost)/lib -lboost_program_options
else ifneq (,$(findstring MINGW,$(UNAME_S)))
    OMPFLAGS   = -fopenmp
    OMPLIBS    = -fopenmp
    EIGENFLAGS =
    BOOSTFLAGS =
    BOOSTLIBS  = -lboost_program_options-mt
else
    OMPFLAGS   = -fopenmp
    OMPLIBS    = -fopenmp
    EIGENFLAGS =
    BOOSTFLAGS =
    BOOSTLIBS  = -lboost_program_options
endif
# c++14 (not c++11): current Homebrew Eigen (5.x) requires c++14 to compile;
# c++14 is a strict superset of c++11 so this doesn't affect Linux/Windows.
CPPFLAGS = --std=c++14 -w -I $(DIR_INC) $(OMPFLAGS) $(EIGENFLAGS) $(BOOSTFLAGS)
LDLIBS = $(BOOSTLIBS) $(OMPLIBS)
# define variable path
DIR_INC = include
DIR_SRC = source
DIR_BIN = bin

vpath %.cpp $(DIR_SRC)
vpath %.h   $(DIR_INC)
vpath %.h   $(DIR_SRC)

HEADERS_COMMON := $(notdir $(wildcard $(DIR_INC)/*.h))
HEADERS_source := $(notdir $(wildcard source/*.h))
SRCS_source = $(wildcard source/*.cpp)
OBJS_source = $(SRCS_source:.cpp=.o)
BIN := $(DIR_BIN)/calPDIF

.PHONY : all
all : $(BIN)

$(DIR_BIN)/calPDIF : $(OBJS_source) $(DIR_BIN) $(HEADERS_COMMON) $(HEADERS_source)
	$(CXX) $(CPPFLAGS) -o $(DIR_BIN)/calPDIF $(OBJS_source) $(LDLIBS)

.PHONY : debug
debug : CPPFLAGS += -DDEBUG
debug : $(BIN)

$(DIR_BIN) : 
	@mkdir -p $@

.PHONY : clean
clean:
	rm -rf $(DIR_BIN)
