/*
 * AutoVehi - Arduino Mega Motor Controller
 * Board: Arduino Mega 2560
 * Motor Driver: DRI0042 x3
 *
 * Current pin assignment:
 * Steering S: PWM D2, IN1 D22, IN2 D23
 * Right R:    PWM D3, IN1 D24, IN2 D25
 * Left L:     PWM D4, IN1 D26, IN2 D27
 *
 * Commands:
 *   M <left_pwm> <right_pwm>
 *     example: M 100 100
 *
 *   ST <steer_pwm> <duration_ms>
 *     example: ST 120 150
 *     example: ST -120 150
 *
 *   SC
 *     Reset software steering estimate to center
 *
 *   STOP
 */

const int S_PWM = 2;
const int S_IN1 = 22;
const int S_IN2 = 23;

const int R_PWM = 3;
const int R_IN1 = 24;
const int R_IN2 = 25;

const int L_PWM = 4;
const int L_IN1 = 26;
const int L_IN2 = 27;

// Safety limits
const int MAX_DRIVE_PWM = 180;
const int MAX_STEER_PWM = 140;
const int MAX_STEER_DURATION_MS = 250;

// Software-only steering estimate.
// This is not a real steering angle.
// It only prevents pushing the steering motor too long in one direction.
const int STEER_EST_MIN = -700;
const int STEER_EST_MAX = 700;
int steerEstimate = 0;

// Timed steering state
bool steeringActive = false;
unsigned long steeringStopTime = 0;

String inputLine = "";

void setup() {
  Serial.begin(115200);

  pinMode(S_PWM, OUTPUT);
  pinMode(S_IN1, OUTPUT);
  pinMode(S_IN2, OUTPUT);

  pinMode(R_PWM, OUTPUT);
  pinMode(R_IN1, OUTPUT);
  pinMode(R_IN2, OUTPUT);

  pinMode(L_PWM, OUTPUT);
  pinMode(L_IN1, OUTPUT);
  pinMode(L_IN2, OUTPUT);

  stopAll();

  Serial.println("READY");
}

void loop() {
  readSerialCommand();
  updateTimedSteering();
}

void readSerialCommand() {
  while (Serial.available() > 0) {
    char c = Serial.read();

    if (c == '\n') {
      parseCommand(inputLine);
      inputLine = "";
    } else {
      inputLine += c;
    }
  }
}

void parseCommand(String cmd) {
  cmd.trim();

  if (cmd.length() == 0) {
    return;
  }

  if (cmd == "STOP") {
    stopAll();
    Serial.println("OK STOP");
    return;
  }

  if (cmd == "SC") {
    steerEstimate = 0;
    stopSteering();
    Serial.println("OK SC 0");
    return;
  }

  // M left_pwm right_pwm
  if (cmd.startsWith("M ")) {
    int firstSpace = cmd.indexOf(' ');
    int secondSpace = cmd.indexOf(' ', firstSpace + 1);

    if (secondSpace < 0) {
      Serial.println("ERR M FORMAT");
      return;
    }

    int leftPwm = cmd.substring(firstSpace + 1, secondSpace).toInt();
    int rightPwm = cmd.substring(secondSpace + 1).toInt();

    leftPwm = constrain(leftPwm, -MAX_DRIVE_PWM, MAX_DRIVE_PWM);
    rightPwm = constrain(rightPwm, -MAX_DRIVE_PWM, MAX_DRIVE_PWM);

    setMotor(L_PWM, L_IN1, L_IN2, leftPwm);
    setMotor(R_PWM, R_IN1, R_IN2, rightPwm);

    Serial.print("OK M ");
    Serial.print(leftPwm);
    Serial.print(" ");
    Serial.println(rightPwm);
    return;
  }

  // ST steer_pwm duration_ms
  if (cmd.startsWith("ST ")) {
    int firstSpace = cmd.indexOf(' ');
    int secondSpace = cmd.indexOf(' ', firstSpace + 1);

    if (secondSpace < 0) {
      Serial.println("ERR ST FORMAT");
      return;
    }

    int steerPwm = cmd.substring(firstSpace + 1, secondSpace).toInt();
    int durationMs = cmd.substring(secondSpace + 1).toInt();

    timedSteering(steerPwm, durationMs);
    return;
  }

  Serial.print("ERR UNKNOWN ");
  Serial.println(cmd);
}

void timedSteering(int steerPwm, int durationMs) {
  steerPwm = constrain(steerPwm, -MAX_STEER_PWM, MAX_STEER_PWM);
  durationMs = constrain(durationMs, 0, MAX_STEER_DURATION_MS);

  if (steerPwm == 0 || durationMs == 0) {
    stopSteering();
    Serial.println("OK ST 0 0");
    return;
  }

  int direction = (steerPwm > 0) ? 1 : -1;
  int estimatedNext = steerEstimate + direction * durationMs;

  if (estimatedNext > STEER_EST_MAX) {
    Serial.println("ERR STEER RIGHT LIMIT");
    stopSteering();
    return;
  }

  if (estimatedNext < STEER_EST_MIN) {
    Serial.println("ERR STEER LEFT LIMIT");
    stopSteering();
    return;
  }

  steerEstimate = estimatedNext;

  setMotor(S_PWM, S_IN1, S_IN2, steerPwm);

  steeringActive = true;
  steeringStopTime = millis() + durationMs;

  Serial.print("OK ST ");
  Serial.print(steerPwm);
  Serial.print(" ");
  Serial.print(durationMs);
  Serial.print(" EST ");
  Serial.println(steerEstimate);
}

void updateTimedSteering() {
  if (!steeringActive) {
    return;
  }

  if ((long)(millis() - steeringStopTime) >= 0) {
    stopSteering();
    Serial.print("OK STEER DONE EST ");
    Serial.println(steerEstimate);
  }
}

void setMotor(int pwmPin, int in1Pin, int in2Pin, int pwmValue) {
  pwmValue = constrain(pwmValue, -255, 255);

  if (pwmValue > 0) {
    digitalWrite(in1Pin, HIGH);
    digitalWrite(in2Pin, LOW);
    analogWrite(pwmPin, pwmValue);
  } else if (pwmValue < 0) {
    digitalWrite(in1Pin, LOW);
    digitalWrite(in2Pin, HIGH);
    analogWrite(pwmPin, -pwmValue);
  } else {
    digitalWrite(in1Pin, LOW);
    digitalWrite(in2Pin, LOW);
    analogWrite(pwmPin, 0);
  }
}

void stopSteering() {
  setMotor(S_PWM, S_IN1, S_IN2, 0);
  steeringActive = false;
}

void stopDrive() {
  setMotor(L_PWM, L_IN1, L_IN2, 0);
  setMotor(R_PWM, R_IN1, R_IN2, 0);
}

void stopAll() {
  stopSteering();
  stopDrive();
}
