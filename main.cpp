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
  double sweep_step = 0.1;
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
      std::uniform_int_distribution<size_t> dist_i(0, num_rows - 1);
      std::uniform_int_distribution<size_t> dist_j(0, num_cols - 1);

      int sweep_steps = static_cast<int>(sweep_step * num_rows * num_cols);
      for (int k = 0; k < sweep_steps; k++) {
            size_t index_i = dist_i(rng);
            size_t index_j = dist_j(rng);
            metropolis(index_i, index_j);
      }
  }

  void metropolis(size_t const i, size_t const j) {
    assert(i < num_rows && j < num_cols && "Out of index i or j");
    // changing state delta(s) = +- 2
    int sign = state[i * num_rows + j] / abs(state[i * num_rows + j]);
    const double deltaS = - static_cast<double> (-2 * sign) * interacted_j;
    double deltaE = 0;
    if (i >= 1) deltaE += deltaS * state[(i - 1) * num_rows + j];
    if (j >= 1) deltaE += deltaS * state[i * num_rows + j - 1];
    if (i < num_rows - 1) deltaE += deltaS * state[(i + 1) * num_rows + j];
    if (j < num_cols - 1) deltaE += deltaS * state[i * num_rows + j + 1];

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
  int ising_grid_gap = 1;
  double interacted_j = 1;
  double interacted_beta = 0.6;
  IsingGrid isingGrid{(size_t) SCREEN_WIDTH / ising_grid_gap, (size_t) SCREEN_HEIGHT / ising_grid_gap, interacted_j, interacted_beta};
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