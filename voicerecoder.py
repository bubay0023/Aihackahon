import sounddevice as sd
import scipy.io.wavfile as wav
import keyboard
import time


def record_audio():
  print("Press Enter to start recoding......")
  input()  # Wait for the user to press Enter
  print("Recoding.... Press Enter again to stop")

  
  fs = 44100
  channels = 2

  print(sd.query_devices())  # List devices
  sd.default.device = (int(input("Enter the input device index: ")))  # Set input and output devices (change as needed)

  start_time = time.time()
  recording = sd.rec(int(fs * 300), samplerate=fs, channels=channels)

  input()  # Wait for the user to press Enter
  print("Stopping")

  sd.stop()

  duration = time.time() - start_time

  wav.write("output.wav", fs, recording[:int(duration * fs)])


if __name__ == "__main__":
    record_audio()
    print("Audio recorded and saved as output.wav")