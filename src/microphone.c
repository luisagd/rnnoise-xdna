// One stable source lets applications keep their microphone mute across mode
// changes. Both streams use the ordinary PipeWire main loop. Never wait on XDNA
// in the RT thread.
#include <math.h>
#include <pipewire/pipewire.h>
#include <signal.h>
#include <spa/param/audio/format-utils.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "bridge.h"

static const char *option(const char *key, const char *fallback) {
  const char *value = getenv(key);
  if (value && *value)
    return value;
  return fallback;
}

enum { CAPACITY = 8192 };
static struct pw_main_loop *loop;
static struct pw_stream *capture, *source;
static DenoiseState *model;
static float input[HOP], queue[CAPACITY];
static unsigned fill, head, count;
static bool enabled, fault, stopping;
static const char *disabled_file;

static void reset_model(void) {
  if (model)
    rnnoise_destroy(model);
  model = NULL;
}

static void clear_audio(void) {
  fill = head = count = 0;
  reset_model();
}

static const char *mode_name(void) {
  if (fault)
    return "unavailable";
  return enabled ? "on" : "off";
}

static void report(void) {
  const char *mode = mode_name();
  fprintf(stderr, "RNNoise Full: %s\n", mode);
  if (source)
    pw_stream_update_properties(
        source, &SPA_DICT_ITEMS(SPA_DICT_ITEM_INIT("rnnoise.enabled", mode)));
}

static void bypass(bool failed) {
  enabled = false;
  fault = failed;
  if (failed) {
    // Preserve pending output and let the caller forward this frame.
    reset_model();
  } else {
    clear_audio();
  }
  rn_mode(false);
  report();
}

static void reload_mode(void *unused, int sig) {
  if (access(disabled_file, F_OK) == 0) {
    bypass(false);
    return;
  }
  if (enabled)
    return;
  // Warm up all eight layers before reading microphone data.
  clear_audio();
  rn_mode(true);
  DenoiseState *probe = rnnoise_create(NULL);
  if (!probe) {
    bypass(true);
    return;
  }
  float x[HOP], y[HOP];
  for (int j = 0; j < HOP; j++)
    x[j] = 3000.f * sinf(j * .073f);
  for (int i = 0; i < 4; i++)
    rnnoise_process_frame(probe, y, x);
  rnnoise_destroy(probe);
  if (rn_calls() < LAYERS) {
    bypass(true);
    return;
  }
  enabled = true;
  fault = false;
  report();
}

static void push(float v) {
  // Drop one frame on overflow to bound latency.
  if (count == CAPACITY) {
    head = (head + HOP) % CAPACITY;
    count -= HOP;
  }
  queue[(head + count) % CAPACITY] = v;
  count++;
}

static void process_frame(void) {
  float output[HOP];
  if (!model)
    model = rnnoise_create(NULL);
  if (model)
    rnnoise_process_frame(model, output, input);
  if (!model || rn_calls() < 0) {
    bypass(true);
    memcpy(output, input, sizeof(output));
  }
  for (int i = 0; i < HOP; i++)
    push(output[i] / 32768.f);
}

static void read_input(void *unused) {
  struct pw_buffer *buf;
  while ((buf = pw_stream_dequeue_buffer(capture))) {
    struct spa_data *d = buf->buffer->datas;
    unsigned offset = d->chunk->offset;
    if (d->data && offset < d->maxsize) {
      const float *samples = (const float *)((char *)d->data + offset);
      unsigned length =
          SPA_MIN(d->chunk->size, d->maxsize - offset) / sizeof(float);
      for (unsigned i = 0; i < length; i++) {
        if (!enabled) {
          push(samples[i]);
          continue;
        }
        input[fill++] = samples[i] * 32768.f;
        if (fill < HOP)
          continue;
        fill = 0;
        process_frame();
      }
    }
    pw_stream_queue_buffer(capture, buf);
  }
}

static void write_output(void *unused) {
  struct pw_buffer *buf = pw_stream_dequeue_buffer(source);
  if (!buf)
    return;
  struct spa_data *d = buf->buffer->datas;
  float *out = d->data;
  unsigned length = d->maxsize / sizeof(float);
  if (buf->requested && buf->requested < length)
    length = buf->requested;
  if (!out)
    length = 0;
  for (unsigned i = 0; i < length; i++) {
    out[i] = 0;
    if (count) {
      out[i] = queue[head];
      head = (head + 1) % CAPACITY;
      count--;
    }
  }
  d->chunk->offset = 0;
  d->chunk->stride = sizeof(float);
  d->chunk->size = length * sizeof(float);
  pw_stream_queue_buffer(source, buf);
}

static void state_changed(void *data, enum pw_stream_state old,
                          enum pw_stream_state state, const char *error) {
  struct pw_stream *s = *(struct pw_stream **)data;
  if (stopping)
    return;
  if (state == PW_STREAM_STATE_ERROR || state == PW_STREAM_STATE_UNCONNECTED) {
    fprintf(stderr, "PipeWire disconnected: %s\n",
            error ? error : "session ended");
    pw_main_loop_quit(loop);
    return;
  }
  if (state == PW_STREAM_STATE_PAUSED) {
    if (s == source)
      pw_stream_set_active(capture, false);
    clear_audio();
  } else if (s == source && state == PW_STREAM_STATE_STREAMING) {
    clear_audio();
    pw_stream_set_active(capture, true);
  }
}

static const struct pw_stream_events input_events = {
    PW_VERSION_STREAM_EVENTS, .state_changed = state_changed,
    .process = read_input};

static const struct pw_stream_events output_events = {
    PW_VERSION_STREAM_EVENTS, .state_changed = state_changed,
    .process = write_output};
static int connect_stream(bool output) {
  struct pw_properties *props =
      pw_properties_new(PW_KEY_AUDIO_CHANNELS, "1", PW_KEY_NODE_LATENCY,
                        "480/48000", PW_KEY_NODE_VIRTUAL, "true", NULL);
  enum pw_stream_flags flags = PW_STREAM_FLAG_MAP_BUFFERS;
  if (!props)
    return -1;
  if (output) {
    pw_properties_set(props, PW_KEY_MEDIA_CLASS, "Audio/Source");
    pw_properties_set(props, PW_KEY_NODE_NAME,
                      option("MIC_NAME", "rnnoise.xdna"));
    pw_properties_set(props, PW_KEY_NODE_DESCRIPTION,
                      option("MIC_DESCRIPTION", "RNNoise (XDNA)"));
    pw_properties_set(props, PW_KEY_PRIORITY_SESSION,
                      option("MIC_PRIORITY", "1"));
    pw_properties_set(props, "rnnoise.enabled", mode_name());
  } else {
    flags |= PW_STREAM_FLAG_INACTIVE | PW_STREAM_FLAG_AUTOCONNECT;
    pw_properties_set(props, PW_KEY_NODE_NAME, "rnnoise.xdna.capture");
    pw_properties_set(props, PW_KEY_TARGET_OBJECT, getenv("MIC_INPUT"));
    pw_properties_set(props, "node.dont-fallback", "true");
    pw_properties_set(props, "node.linger", "true");
    pw_properties_set(props, "node.dont-move", "true");
  }
  struct pw_stream **s = output ? &source : &capture;
  *s = pw_stream_new_simple(pw_main_loop_get_loop(loop),
                            output ? "RNNoise (XDNA)" : "RNNoise input", props,
                            output ? &output_events : &input_events, s);
  if (!*s)
    return -1;
  unsigned char storage[1024];
  struct spa_pod_builder b = SPA_POD_BUILDER_INIT(storage, sizeof(storage));
  struct spa_audio_info_raw info = {.format = SPA_AUDIO_FORMAT_F32,
                                    .rate = 48000,
                                    .channels = 1,
                                    .position = {SPA_AUDIO_CHANNEL_MONO}};
  const struct spa_pod *params[] = {
      spa_format_audio_raw_build(&b, SPA_PARAM_EnumFormat, &info)};
  return pw_stream_connect(*s,
                           output ? PW_DIRECTION_OUTPUT : PW_DIRECTION_INPUT,
                           PW_ID_ANY, flags, params, 1);
}

static void quit(void *data, int sig) {
  stopping = true;
  pw_main_loop_quit(loop);
}

int main(int argc, char **argv) {
  const char *target = option("MIC_INPUT", NULL);
  if (argc != 2 || !target ||
      !strcmp(target, option("MIC_NAME", "rnnoise.xdna"))) {
    fprintf(stderr, "Set MIC_INPUT to a distinct PipeWire input node name.\n");
    return 2;
  }
  disabled_file = argv[1];
  pw_init(NULL, NULL);
  loop = pw_main_loop_new(NULL);
  if (!loop)
    return 1;
  struct pw_loop *l = pw_main_loop_get_loop(loop);
  pw_loop_add_signal(l, SIGTERM, quit, NULL);
  pw_loop_add_signal(l, SIGINT, quit, NULL);
  pw_loop_add_signal(l, SIGHUP, reload_mode, NULL);
  reload_mode(NULL, 0);
  if (connect_stream(false) == 0 && connect_stream(true) == 0)
    pw_main_loop_run(loop);
  int status = stopping ? 0 : 1;
  stopping = true;
  clear_audio();
  if (source)
    pw_stream_destroy(source);
  if (capture)
    pw_stream_destroy(capture);
  rn_mode(false);
  pw_main_loop_destroy(loop);
  pw_deinit();
  return status;
}
