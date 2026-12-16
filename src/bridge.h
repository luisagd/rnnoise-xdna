#pragma once
#include <rnnoise.h>
#include <stdbool.h>
#include <stdint.h>

enum { HOP = 480, LAYERS = 8 };
void rn_mode(bool enabled);
int64_t rn_calls(void);
