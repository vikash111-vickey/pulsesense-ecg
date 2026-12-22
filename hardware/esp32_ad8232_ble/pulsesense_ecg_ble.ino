/*
 * PulseSense — ESP32 + AD8232 Single-Lead ECG BLE Streamer
 * EDUCATIONAL SCREENING PROTOTYPE — NOT A MEDICAL DEVICE.
 *
 * SAFETY WARNING:
 *   POWER THE ESP32 FROM A BATTERY (e.g. LiPo or isolated USB power bank) ONLY
 *   WHILE ELECTRODES ARE ATTACHED TO SKIN. NEVER CONNECT TO A WALL CHARGER
 *   OR MAINS-POWERED COMPUTER USB PORT DURING ELECTRODE RECORDING.
 *
 * Wiring:
 *   AD8232 3.3V   -> ESP32 3V3
 *   AD8232 GND    -> ESP32 GND
 *   AD8232 OUTPUT -> ESP32 GPIO 34 (ADC1_CH6)
 *   AD8232 LO+    -> ESP32 GPIO 32
 *   AD8232 LO-    -> ESP32 GPIO 33
 */

#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

#define ECG_ADC_PIN 34
#define LO_PLUS_PIN 32
#define LO_MINUS_PIN 33

#define SAMPLE_RATE_HZ 250
#define BATCH_SAMPLES 20

static const char* SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b";
static const char* ECG_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8";

BLECharacteristic* pEcgChar = nullptr;
bool deviceConnected = false;

int16_t packetBuffer[BATCH_SAMPLES];
uint8_t bufferIndex = 0;
unsigned long lastSampleMicros = 0;
const unsigned long samplePeriodMicros = 1000000UL / SAMPLE_RATE_HZ;

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* pServer) override {
    deviceConnected = true;
  }
  void onDisconnect(BLEServer* pServer) override {
    deviceConnected = false;
    BLEDevice::startAdvertising();
  }
};

void setup() {
  Serial.begin(115200);
  pinMode(LO_PLUS_PIN, INPUT);
  pinMode(LO_MINUS_PIN, INPUT);
  analogReadResolution(12); // 0..4095

  BLEDevice::init("PulseSense-ECG");
  BLEServer* pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  BLEService* pService = pServer->createService(SERVICE_UUID);
  pEcgChar = pService->createCharacteristic(
      ECG_CHAR_UUID,
      BLECharacteristic::PROPERTY_NOTIFY
  );
  pEcgChar->addDescriptor(new BLE2902());
  pService->start();

  BLEAdvertising* pAdvertising = BLEDevice::getAdvertising();
  pAdvertising->addServiceUUID(SERVICE_UUID);
  pAdvertising->setScanResponse(true);
  BLEDevice::startAdvertising();
  lastSampleMicros = micros();
}

void loop() {
  unsigned long now = micros();
  if ((unsigned long)(now - lastSampleMicros) < samplePeriodMicros) {
    return;
  }
  lastSampleMicros += samplePeriodMicros;

  int16_t mvScaled = 0;
  if (digitalRead(LO_PLUS_PIN) == 1 || digitalRead(LO_MINUS_PIN) == 1) {
    // Leads-off sentinel: flatline 0 until electrodes have skin contact
    mvScaled = 0;
  } else {
    int raw = analogRead(ECG_ADC_PIN);
    // Center around 2048 -> signed microvolts-like integer (-2048..2047)
    mvScaled = (int16_t)(raw - 2048);
  }

  packetBuffer[bufferIndex++] = mvScaled;
  if (bufferIndex >= BATCH_SAMPLES) {
    if (deviceConnected && pEcgChar != nullptr) {
      pEcgChar->setValue((uint8_t*)packetBuffer, BATCH_SAMPLES * sizeof(int16_t));
      pEcgChar->notify();
    }
    bufferIndex = 0;
  }
}
