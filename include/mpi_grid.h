#ifndef MPI_GRID_H
#define MPI_GRID_H

#ifdef USE_MPI
#include "grid.h"

#include <mpi.h>

MPI_Comm create_cartesian_grid(const Grid &grid);
Block cartesian_block(const Grid &grid, MPI_Comm cart);
#endif

#endif
