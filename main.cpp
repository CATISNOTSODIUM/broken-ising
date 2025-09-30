#include <assert.h>

#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include <random>
#include <omp.h>

#include "raylib.h"
#define SCREEN_WIDTH 600
#define SCREEN_HEIGHT 600

class IsingGrid {
private:
  size_t num_rows, num_cols;
  // interaction term j
  double interacted_j;
  double interacted_beta;
  std::vector<int8_t> state;
public:
  IsingGrid(size_t const num_rows, size_t const num_cols, double const j, double const beta): num_rows(num_rows), num_cols(num_cols), interacted_j(j),
      interacted_beta(beta) {
    state = std::vector<int8_t>(num_rows * num_cols, 0);
    srand(time(nullptr));


    for (int i = 0; i < num_rows; i++) {
      for (int j = 0; j < num_cols; j++) {
        state[i * num_rows + j] = rand() % 2 == 0 ? 1 : -1;
      }
    }
  }

  void update() {
      thread_local std::mt19937 rng(std::random_device{}() + omp_get_thread_num());

      double sweep_steps = num_rows * num_cols;
      constexpr int row_strip_size = 10;
      int num_domain = num_rows / row_strip_size;
      int sweep_steps_per_strip = static_cast<int>(sweep_steps / num_domain);
      // Let's parallelize this thing
      #pragma omp parallel
      {
          thread_local std::mt19937 rng(std::random_device{}() + omp_get_thread_num());
          #pragma omp for
          for (int offset = 0; offset < num_rows; offset += row_strip_size) {
            std::uniform_int_distribution<size_t> dist_i(1, row_strip_size - 2); // Trim border (for now)
            std::uniform_int_distribution<size_t> dist_j(0, num_cols - 1);
            for (int k = 0; k < sweep_steps_per_strip; k++) {
              size_t index_i = dist_i(rng) + offset;
              size_t index_j = dist_j(rng);
              metropolis(state, index_i, index_j);
            }
          }
      }

  }

  void metropolis(std::vector<int8_t>& state, size_t const i, size_t const j) {
    assert(i < num_rows && j < num_cols && "Out of index i or j");
    // changing state delta(s) = +- 2
    int sign = state[i * num_rows + j] / abs(state[i * num_rows + j]);
    const double deltaS = - static_cast<double> (-2 * sign) * interacted_j;
    double deltaE = 0;
    deltaE += deltaS * state[i * num_rows + (j + 1) % num_cols];
    deltaE += deltaS * state[i * num_rows + (j + num_cols - 1) % num_cols];
    deltaE += deltaS * state[((i + num_rows - 1) % num_rows) * num_rows + j];
    deltaE += deltaS * state[((i + 1) % num_rows) * num_rows + j];

    constexpr double beta = 1.3;
    double p = -beta * deltaE;
    const bool is_flip = log((double) rand() / (RAND_MAX)) < p;
    if (deltaE < 0 || is_flip) {
      state[i * num_rows + j] *= -1;
    }
  }

  void render() const {
    int dx = SCREEN_WIDTH / num_cols;
    int dy = SCREEN_HEIGHT / num_rows;
    for (int i = 0; i < num_rows; i++) {
      for (int j = 0; j < num_cols; j++) {
        if (state[i * num_rows + j] == -1) {
          DrawRectangle(j * dx, i * dy, dx, dy, BLACK);
        }
      }
    }
  }
};

int main()
{
  InitWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "pixels");
  int ising_grid_gap = 2;
  double interacted_j = 1;
  double interacted_beta = 0.6;
  IsingGrid isingGrid{(size_t) SCREEN_WIDTH / ising_grid_gap, (size_t) SCREEN_HEIGHT / ising_grid_gap, interacted_j, interacted_beta};
  omp_set_num_threads(8);
  // Instrument
  size_t counter = 0;
  double average_frame_time = 0;
  while (!WindowShouldClose())
  {
    ClearBackground(RAYWHITE);
    float deltaTime = GetFrameTime();
    average_frame_time = (average_frame_time * counter + deltaTime) / (counter + 1);
    counter++;

    isingGrid.update();
    BeginDrawing();
    // Render
    isingGrid.render();
    EndDrawing();
  }

  CloseWindow();
  std::cout << "FPS: " << 1 / average_frame_time << std::endl;
  return 0;
}