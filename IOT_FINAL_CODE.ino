#define BLYNK_TEMPLATE_ID "TMPL3Qd6-2RJJ"
#define BLYNK_TEMPLATE_NAME "Car parking system"
#define BLYNK_AUTH_TOKEN "IPNyYPWXr_ZHL0Xdj0j520r9ed3QJvi7"

#define BLYNK_PRINT Serial

#include <WiFi.h>
#include <BlynkSimpleEsp32.h>
#include <Wire.h>
#include <hd44780.h>
#include <hd44780ioClass/hd44780_I2Cexp.h>
#include <ESP32Servo.h>
#include <time.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

#include "model.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ==================== WIFI ====================
const char* ssid = "Jeev";
const char* pass = "Dreamisgod1";

// ==================== FIREBASE ====================
#define FIREBASE_HOST "https://parkingsystem-17c6b-default-rtdb.asia-southeast1.firebasedatabase.app/"
#define FIREBASE_AUTH "U36B5jNR5kggO1YyTRu9Yg4McAlRhNjRg5Wim0ia"

// ==================== LCD ====================
hd44780_I2Cexp lcd;

// ==================== SERVO ====================
Servo entryServo;
Servo exitServo;

#define ENTRY_SERVO_PIN 13
#define EXIT_SERVO_PIN  15

// ==================== IR SENSORS ====================
#define IR_ENTRY 32
#define IR_EXIT  33

#define IR_S1 26
#define IR_S2 4
#define IR_S3 25
#define IR_S4 34

// ==================== SYSTEM ====================
const int TOTAL_SLOTS = 4;
int parkedCars = 0;

// ==================== BLYNK ====================
#define VP_AVAILABLE V1
#define VP_OCCUPIED  V2
#define VP_FEE       V4
#define VP_PREDICT   V5
#define VP_S1        V6
#define VP_S2        V7
#define VP_S3        V8
#define VP_S4        V9

// ==================== RESERVATION ====================
bool reservedSlots[4]  = {false, false, false, false};
bool prevSlotState[4]  = {false, false, false, false};
int  prevParkedCars    = -1;
bool wasFull           = false;
bool mlReady           = false;  // tracks if TFLite init succeeded

// ==================== TFLITE GLOBALS ====================
static const tflite::Model* tfl_model           = nullptr;
static tflite::MicroInterpreter* tfl_interpreter = nullptr;
static TfLiteTensor* tfl_input  = nullptr;
static TfLiteTensor* tfl_output = nullptr;

constexpr int kTensorArenaSize = 60 * 1024;  // increased from 30k
static uint8_t tensor_arena[kTensorArenaSize];

// ==================== TIMERS ====================
unsigned long lastMLUpdate = 0;
const unsigned long ML_UPDATE_INTERVAL = 60000;

int lastPredictedCars = 0;
int lastFee           = 20;

// ==================== TIME ====================
void setupTime() {
  // Use 3 servers for reliability
  configTime(19800, 0, "pool.ntp.org", "time.google.com", "time.cloudflare.com");

  struct tm t;
  int attempts = 0;
  Serial.print("Waiting for NTP");
  while (!getLocalTime(&t) && attempts < 40) {  // 40 × 500ms = 20 seconds max
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (getLocalTime(&t)) {
    Serial.println("\nNTP sync OK");
  } else {
    Serial.println("\nNTP FAILED - using default time");
    // Set a fallback time so timestamps aren't "unknown"
    struct timeval tv = { .tv_sec = 1700000000 };  // fallback epoch
    settimeofday(&tv, NULL);
  }
}

int getMinute() {
  struct tm t;
  if (!getLocalTime(&t)) return 30;
  return t.tm_min;
}

int getHour() {
  struct tm t;
  if (!getLocalTime(&t)) return 12;
  return t.tm_hour;
}

int getDay() {
  struct tm t;
  if (!getLocalTime(&t)) return 1;
  return t.tm_wday;
}

String getTimestamp() {
  struct tm t;
  if (!getLocalTime(&t)) return "unknown";
  char buf[25];
  strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &t);
  return String(buf);
}

String getDateStr() {
  struct tm t;
  if (!getLocalTime(&t)) return "unknown";
  char buf[12];
  strftime(buf, sizeof(buf), "%Y-%m-%d", &t);
  return String(buf);
}

// ==================== SERVO ====================
void moveServoSmooth(Servo &s, int from, int to) {
  int step = (to > from) ? 1 : -1;
  for (int pos = from; pos != to; pos += step) {
    s.write(pos);
    delay(10);
  }
  s.write(to);
}

void openGate(Servo &s) {
  moveServoSmooth(s, 90, 0);
  delay(2000);
  moveServoSmooth(s, 0, 90);
}

// ==================== SLOT COUNT ====================
int calculateParkedCars() {
  int count = 0;
  if (digitalRead(IR_S1) == LOW || reservedSlots[0]) count++;
  if (digitalRead(IR_S2) == LOW || reservedSlots[1]) count++;
  if (digitalRead(IR_S3) == LOW || reservedSlots[2]) count++;
  if (digitalRead(IR_S4) == LOW || reservedSlots[3]) count++;
  return count;
}

// ==================== FIREBASE LOG ====================
void logToFirebase(int slotNumber, String eventType) {
  if (WiFi.status() != WL_CONNECTED) return;

  HTTPClient http;
  String url = String(FIREBASE_HOST) + "/parking_logs/" + getDateStr() + ".json?auth=" + FIREBASE_AUTH;

  StaticJsonDocument<200> doc;
  doc["slot"]      = slotNumber;
  doc["event"]     = eventType;
  doc["timestamp"] = getTimestamp();
  doc["day"]       = getDay();

  String payload;
  serializeJson(doc, payload);

  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  int httpCode = http.POST(payload);

  if (httpCode == 200 || httpCode == 201) {
    Serial.println("Firebase log OK: " + payload);
  } else {
    Serial.print("Firebase error: ");
    Serial.println(httpCode);
  }
  http.end();
}

// ==================== SLOT STATUS ====================
void updateSlotStatus() {
  Blynk.virtualWrite(VP_S1, reservedSlots[0] ? "Reserved" : (digitalRead(IR_S1) == LOW ? "Occupied" : "Empty"));
  Blynk.virtualWrite(VP_S2, reservedSlots[1] ? "Reserved" : (digitalRead(IR_S2) == LOW ? "Occupied" : "Empty"));
  Blynk.virtualWrite(VP_S3, reservedSlots[2] ? "Reserved" : (digitalRead(IR_S3) == LOW ? "Occupied" : "Empty"));
  Blynk.virtualWrite(VP_S4, reservedSlots[3] ? "Reserved" : (digitalRead(IR_S4) == LOW ? "Occupied" : "Empty"));
}

// ==================== RESERVED CHECK ====================
void checkReservedFilled() {
  bool current[4];
  current[0] = (digitalRead(IR_S1) == LOW);
  current[1] = (digitalRead(IR_S2) == LOW);
  current[2] = (digitalRead(IR_S3) == LOW);
  current[3] = (digitalRead(IR_S4) == LOW);

  for (int i = 0; i < 4; i++) {
    if (current[i] && !prevSlotState[i]) {
      logToFirebase(i + 1, "ENTRY");
      if (reservedSlots[i]) {
        lcd.clear();
        lcd.print("S");
        lcd.print(i + 1);
        lcd.print(" Reserved");
        lcd.setCursor(0, 1);
        lcd.print("Now Filled");
        delay(2000);
        reservedSlots[i] = false;
        if (Blynk.connected()) updateSlotStatus();
      }
    }
    if (!current[i] && prevSlotState[i]) {
      logToFirebase(i + 1, "EXIT");
    }
    prevSlotState[i] = current[i];
  }
}

// ==================== ML PREDICTION ====================
int predictCarsML(int hour, int minute, int day) {
  if (!mlReady) return 2;  // fallback if TFLite failed to init

  const float ML_TWO_PI = 2.0f * 3.14159265f;

  float h_sin = sinf(ML_TWO_PI * hour   / 24.0f);
  float h_cos = cosf(ML_TWO_PI * hour   / 24.0f);
  float m_sin = sinf(ML_TWO_PI * minute / 60.0f);
  float m_cos = cosf(ML_TWO_PI * minute / 60.0f);
  float d_sin = sinf(ML_TWO_PI * day    /  7.0f);
  float d_cos = cosf(ML_TWO_PI * day    /  7.0f);

  tfl_input->data.f[0] = h_sin;
  tfl_input->data.f[1] = h_cos;
  tfl_input->data.f[2] = m_sin;
  tfl_input->data.f[3] = m_cos;
  tfl_input->data.f[4] = d_sin;
  tfl_input->data.f[5] = d_cos;

  TfLiteStatus status = tfl_interpreter->Invoke();
  if (status != kTfLiteOk) {
    Serial.println("Inference Failed");
    return 2;
  }

  float prediction = tfl_output->data.f[0];

  Serial.print("hour="); Serial.print(hour);
  Serial.print(" min=");  Serial.print(minute);
  Serial.print(" day=");  Serial.print(day);
  Serial.print(" raw=");  Serial.print(prediction);
  Serial.print(" pred="); Serial.println(constrain((int)round(prediction), 0, 4));

  return constrain((int)round(prediction), 0, 4);
}

// ==================== FEE ====================
int calculateFee(int predictedCars) {
  int base   = 20;
  float load = (float)predictedCars / TOTAL_SLOTS;
  return base + (int)(load * 40.0f);
}

// ==================== BLYNK UPDATE ====================
void updateBlynk(int predictedCars, int fee) {
  int available = TOTAL_SLOTS - parkedCars;
  Blynk.virtualWrite(VP_AVAILABLE, available);
  Blynk.virtualWrite(VP_OCCUPIED,  parkedCars);
  Blynk.virtualWrite(VP_FEE,       fee);
  Blynk.virtualWrite(VP_PREDICT,   predictedCars);
}

// ==================== RESERVE BUTTONS ====================
BLYNK_WRITE(V10) {
  reservedSlots[0] = param.asInt();
  if (param.asInt()) Blynk.logEvent("slot_reserved", "Slot 1 has been reserved");
}
BLYNK_WRITE(V11) {
  reservedSlots[1] = param.asInt();
  if (param.asInt()) Blynk.logEvent("slot_reserved", "Slot 2 has been reserved");
}
BLYNK_WRITE(V12) {
  reservedSlots[2] = param.asInt();
  if (param.asInt()) Blynk.logEvent("slot_reserved", "Slot 3 has been reserved");
}
BLYNK_WRITE(V13) {
  reservedSlots[3] = param.asInt();
  if (param.asInt()) Blynk.logEvent("slot_reserved", "Slot 4 has been reserved");
}

// ==================== SETUP ====================
void setup() {
  Serial.begin(115200);

  Wire.begin(21, 22);
  lcd.begin(16, 2);
  lcd.print("Connecting...");

  pinMode(IR_ENTRY, INPUT);
  pinMode(IR_EXIT,  INPUT);
  pinMode(IR_S1,    INPUT);
  pinMode(IR_S2,    INPUT);
  pinMode(IR_S3,    INPUT);
  pinMode(IR_S4,    INPUT);

  entryServo.attach(ENTRY_SERVO_PIN);
  exitServo.attach(EXIT_SERVO_PIN);
  entryServo.write(90);
  exitServo.write(90);

  // ── WIFI ──────────────────────────────────────────
  WiFi.disconnect(true);
  delay(100);
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, pass);

  Serial.print("Connecting to WiFi");
  int retries = 0;
  while (WiFi.status() != WL_CONNECTED && retries < 40) {
    delay(500);
    Serial.print(".");
    retries++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi OK");
    lcd.clear();
    lcd.print("WiFi Connected");
  } else {
    Serial.println("\nWiFi FAILED - restarting");
    lcd.clear();
    lcd.print("WiFi FAILED");
    delay(2000);
    ESP.restart();
  }
  delay(1000);

  // ── BLYNK ─────────────────────────────────────────
  Blynk.config(BLYNK_AUTH_TOKEN);
  Blynk.connect(5000);

  if (Blynk.connected()) {
    Serial.println("Blynk OK");
    lcd.clear();
    lcd.print("Blynk Connected");
  } else {
    Serial.println("Blynk FAILED - continuing anyway");
    lcd.clear();
    lcd.print("Blynk Failed");
  }
  delay(1000);

  // ── TIME ──────────────────────────────────────────
  setupTime();

  // ── TFLITE INIT ───────────────────────────────────
  Serial.println("TFLite: loading model...");
  tfl_model = tflite::GetModel(model_tflite);

  Serial.print("TFLite: model version = ");
  Serial.println(tfl_model->version());  // prints actual version so you can fix mismatch

  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.print("Schema mismatch! Expected: ");
    Serial.print(TFLITE_SCHEMA_VERSION);
    Serial.print(" Got: ");
    Serial.println(tfl_model->version());
    Serial.println("Continuing without ML...");
    // no while(1) — system still boots
  } else {
    Serial.println("TFLite: version OK");

static tflite::MicroMutableOpResolver<8> resolver;  // 7 → 8
resolver.AddFullyConnected();
resolver.AddRelu();
resolver.AddMul();
resolver.AddAdd();
resolver.AddReshape();
resolver.AddMean();
resolver.AddQuantize();
resolver.AddDequantize();  // ← add this // ← added
    Serial.println("TFLite: resolver OK");

    static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize
    );
    tfl_interpreter = &static_interpreter;

    if (tfl_interpreter->AllocateTensors() != kTfLiteOk) {
      Serial.println("TFLite: tensor allocation FAILED - continuing without ML");
      // no while(1) — system still boots
    } else {
      Serial.println("TFLite: tensors OK");
      tfl_input  = tfl_interpreter->input(0);
      tfl_output = tfl_interpreter->output(0);
      mlReady = true;
      Serial.println("TFLite: ready!");
    }
  }

  // ── Initial values ─────────────────────────────────
  parkedCars        = calculateParkedCars();
  lastPredictedCars = predictCarsML(getHour(), getMinute(), getDay());
  lastFee           = calculateFee(lastPredictedCars);

  if (Blynk.connected()) {
    updateBlynk(lastPredictedCars, lastFee);
    updateSlotStatus();
  }

  lastMLUpdate = millis();

  lcd.clear();
  lcd.print("System Ready");
  Serial.println("=== System Ready ===");
  delay(1000);
}

// ==================== LOOP ====================
void loop() {
  Blynk.run();

  parkedCars = calculateParkedCars();
  checkReservedFilled();

  unsigned long now = millis();

  // ── ML runs every 60 seconds ──────────────────────
  if (now - lastMLUpdate >= ML_UPDATE_INTERVAL) {
    lastMLUpdate      = now;
    lastPredictedCars = predictCarsML(getHour(), getMinute(), getDay());
    lastFee           = calculateFee(lastPredictedCars);
  }

  // ── Blynk: push instantly when occupancy changes ──
  if (parkedCars != prevParkedCars && Blynk.connected()) {
    prevParkedCars = parkedCars;
    updateBlynk(lastPredictedCars, lastFee);
    updateSlotStatus();

    if (parkedCars == TOTAL_SLOTS && !wasFull) {
      wasFull = true;
      Blynk.logEvent("parking_full", "All 4 slots are now occupied");
    } else if (parkedCars < TOTAL_SLOTS && wasFull) {
      wasFull = false;
      Blynk.logEvent("parking_available", String(TOTAL_SLOTS - parkedCars) + " slot(s) now free");
    }
  }

  // ── LCD ───────────────────────────────────────────
  lcd.setCursor(0, 0);
  lcd.print("A:");
  lcd.print(TOTAL_SLOTS - parkedCars);
  lcd.print(" O:");
  lcd.print(parkedCars);
  lcd.print("   ");

  lcd.setCursor(0, 1);
  lcd.print("P:");
  lcd.print(lastPredictedCars);
  lcd.print(" F:");
  lcd.print(lastFee);
  lcd.print("   ");

  // ── ENTRY GATE ────────────────────────────────────
  static bool entryBusy = false;
  if (digitalRead(IR_ENTRY) == LOW && !entryBusy) {
    entryBusy = true;
    if (parkedCars < TOTAL_SLOTS) {
      openGate(entryServo);
    } else {
      Blynk.logEvent("gate_denied", "Entry denied: parking lot is full");
      lcd.clear();
      lcd.print("LOT FULL");
      lcd.setCursor(0, 1);
      lcd.print("Entry Denied");
      delay(2000);
    }
  }
  if (digitalRead(IR_ENTRY) == HIGH) entryBusy = false;

  // ── EXIT GATE ─────────────────────────────────────
  static bool exitBusy = false;
  if (digitalRead(IR_EXIT) == LOW && !exitBusy) {
    exitBusy = true;
    openGate(exitServo);
  }
  if (digitalRead(IR_EXIT) == HIGH) exitBusy = false;

  delay(200);
}