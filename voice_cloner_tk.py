import os
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
from datetime import datetime

import sounddevice as sd
from scipy.io.wavfile import write, read

import torch
import torchaudio
import numpy as np

# ================= PATHS =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOICE_DIR = os.path.join(BASE_DIR, "voices")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(VOICE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= CONFIG =================
SAMPLE_RATE = 22050  # Chatterbox uses 22050 Hz
RECORD_SECONDS = 10
MIN_RECORD_SECONDS = 3  # Minimum recording time for good quality

LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Chinese": "zh",
    "Japanese": "ja",
    "Korean": "ko"
}

# ================= AUDIO =================
class AudioRecorder:
    def __init__(self, callback=None):
        self.is_recording = False
        self.audio_data = []
        self.callback = callback
        self.stream = None
        
    def start_recording(self):
        self.is_recording = True
        self.audio_data = []
        
        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"[WARN] Audio status: {status}")
            if self.is_recording:
                self.audio_data.append(indata.copy())
        
        self.stream = sd.InputStream(
            callback=audio_callback,
            channels=1,
            samplerate=SAMPLE_RATE,
            dtype='float32'
        )
        self.stream.start()
        
    def stop_recording(self):
        self.is_recording = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
        
        if len(self.audio_data) > 0:
            audio = np.concatenate(self.audio_data, axis=0)
            return audio
        return None
    
    def save_recording(self, path, audio_data):
        # Convert float32 to int16 for WAV file
        audio_int16 = (audio_data * 32767).astype(np.int16)
        write(path, SAMPLE_RATE, audio_int16)

def play_audio(path):
    try:
        sr, data = read(path)
        # Convert to float if needed
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        sd.play(data, sr)
        sd.wait()
    except Exception as e:
        print(f"[ERROR] Playing audio: {e}")

# ================= MODEL =================
model = None
model_loading = False

def load_model():
    global model, model_loading
    if model is not None:
        return

    model_loading = True
    # Always use CPU and force map_location when loading to avoid CUDA deserialization errors
    device = "cpu"
    map_location = torch.device("cpu")
    print(f"[INFO] Loading Chatterbox Multilingual TTS on {device.upper()}...")

    try:
        # Patch torch.load before importing and loading the model

        # Save original torch.load
        orig_torch_load = torch.load

        def torch_load_patch(*args, **kwargs):
            # Force map_location to CPU always, regardless of passed values
            kwargs['map_location'] = torch.device('cpu')
            return orig_torch_load(*args, **kwargs)

        torch.load = torch_load_patch

        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        # Pass device=cpu (as torch.load is now patched to use map_location)
        model = ChatterboxMultilingualTTS.from_pretrained(device=device)

        # Restore torch.load so nothing else is affected
        torch.load = orig_torch_load

        print("[INFO] Model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Loading model: {e}")
        model = None
    finally:
        model_loading = False

# ================= GUI =================
class VoiceClonerApp:
    def __init__(self, root):
        self.root = root
        root.title("Chatterbox Voice Cloner Pro")
        root.geometry("850x750")
        root.resizable(False, False)
        
        # Configure style
        style = ttk.Style()
        style.theme_use('clam')
        
        self.recorder = None
        self.recording_thread = None
        self.is_recording = False
        self.record_start_time = 0
        
        self.setup_ui()
        
        self.last_output = None
        self.refresh_voices()
        
        # Start model loading
        threading.Thread(target=self.load_model_with_ui, daemon=True).start()

    def setup_ui(self):
        # ================= HEADER =================
        header = tk.Frame(self.root, bg="#2C3E50", height=80)
        header.pack(fill="x")
        
        tk.Label(
            header,
            text="🎤 Chatterbox Voice Cloner Pro",
            font=("Segoe UI", 22, "bold"),
            bg="#2C3E50",
            fg="white"
        ).pack(pady=20)
        
        # ================= MODEL STATUS =================
        status_frame = ttk.Frame(self.root)
        status_frame.pack(pady=10)
        
        self.status_label = ttk.Label(
            status_frame,
            text="⏳ Loading model...",
            font=("Segoe UI", 10),
            foreground="orange"
        )
        self.status_label.pack()
        
        # ================= VOICE MANAGEMENT =================
        voice_frame = ttk.LabelFrame(self.root, text="Voice Management", padding=10)
        voice_frame.pack(padx=20, pady=10, fill="x")
        
        # Voice selection
        select_frame = ttk.Frame(voice_frame)
        select_frame.pack(fill="x", pady=5)
        
        ttk.Label(select_frame, text="Select Voice:").pack(side="left", padx=5)
        
        self.voice_var = tk.StringVar()
        self.voice_combo = ttk.Combobox(
            select_frame,
            textvariable=self.voice_var,
            width=35,
            state="readonly"
        )
        self.voice_combo.pack(side="left", padx=5, fill="x", expand=True)
        
        ttk.Button(
            select_frame,
            text="▶ Play",
            command=self.play_voice,
            width=10
        ).pack(side="left", padx=5)
        
        ttk.Button(
            select_frame,
            text="🗑 Delete",
            command=self.delete_voice,
            width=10
        ).pack(side="left", padx=5)
        
        # Record controls
        record_frame = ttk.Frame(voice_frame)
        record_frame.pack(fill="x", pady=5)
        
        self.record_btn = ttk.Button(
            record_frame,
            text="🎙 Start Recording",
            command=self.toggle_recording,
            width=20
        )
        self.record_btn.pack(side="left", padx=5)
        
        ttk.Button(
            record_frame,
            text="📂 Upload WAV",
            command=self.upload_voice,
            width=15
        ).pack(side="left", padx=5)
        
        # Recording indicator
        self.recording_indicator = tk.Label(
            record_frame,
            text="",
            font=("Segoe UI", 10),
            fg="red"
        )
        self.recording_indicator.pack(side="left", padx=10)
        
        # Timer
        self.timer_label = tk.Label(
            record_frame,
            text="",
            font=("Segoe UI", 12, "bold"),
            fg="#2C3E50"
        )
        self.timer_label.pack(side="left", padx=5)
        
        # Recording info
        info_text = f"💡 Tip: Record at least {MIN_RECORD_SECONDS} seconds of clear speech for best results"
        ttk.Label(
            voice_frame,
            text=info_text,
            font=("Segoe UI", 9),
            foreground="gray"
        ).pack(pady=5)
        
        # ================= TEXT INPUT =================
        text_frame = ttk.LabelFrame(self.root, text="Text to Generate", padding=10)
        text_frame.pack(padx=20, pady=10, fill="both", expand=True)
        
        self.text = tk.Text(text_frame, height=6, width=90, font=("Segoe UI", 10))
        self.text.pack(fill="both", expand=True)
        
        # Placeholder
        self.text.insert("1.0", "Enter the text you want to generate in the selected voice...")
        self.text.bind("<FocusIn>", self.clear_placeholder)
        self.text.bind("<FocusOut>", self.add_placeholder)
        
        # ================= CONTROLS =================
        controls_frame = ttk.LabelFrame(self.root, text="Generation Settings", padding=10)
        controls_frame.pack(padx=20, pady=10, fill="x")
        
        # Language
        lang_frame = ttk.Frame(controls_frame)
        lang_frame.pack(fill="x", pady=5)
        
        ttk.Label(lang_frame, text="Language:", width=15).pack(side="left", padx=5)
        self.lang = tk.StringVar(value="Hindi")
        lang_combo = ttk.Combobox(
            lang_frame,
            values=list(LANGUAGES.keys()),
            textvariable=self.lang,
            state="readonly",
            width=20
        )
        lang_combo.pack(side="left", padx=5)
        
        # Info label
        ttk.Label(
            lang_frame,
            text="💡 For Hindi audio, select 'Hindi' even if text is in English",
            font=("Segoe UI", 9),
            foreground="blue"
        ).pack(side="left", padx=10)
        
        # Speed
        speed_frame = ttk.Frame(controls_frame)
        speed_frame.pack(fill="x", pady=5)
        
        ttk.Label(speed_frame, text="Speed:", width=15).pack(side="left", padx=5)
        self.speed = tk.DoubleVar(value=1.0)
        speed_scale = ttk.Scale(
            speed_frame,
            from_=0.5,
            to=2.0,
            variable=self.speed,
            length=200,
            command=self.update_speed_label
        )
        speed_scale.pack(side="left", padx=5)
        
        self.speed_label = ttk.Label(speed_frame, text="1.0x")
        self.speed_label.pack(side="left", padx=5)
        
        # Pitch
        pitch_frame = ttk.Frame(controls_frame)
        pitch_frame.pack(fill="x", pady=5)
        
        ttk.Label(pitch_frame, text="Pitch:", width=15).pack(side="left", padx=5)
        self.pitch = tk.DoubleVar(value=1.0)
        pitch_scale = ttk.Scale(
            pitch_frame,
            from_=0.5,
            to=2.0,
            variable=self.pitch,
            length=200,
            command=self.update_pitch_label
        )
        pitch_scale.pack(side="left", padx=5)
        
        self.pitch_label = ttk.Label(pitch_frame, text="1.0x")
        self.pitch_label.pack(side="left", padx=5)
        
        # ================= PROGRESS =================
        progress_frame = ttk.Frame(self.root)
        progress_frame.pack(padx=20, pady=10, fill="x")
        
        self.progress_label = ttk.Label(progress_frame, text="Ready")
        self.progress_label.pack()
        
        self.progress = ttk.Progressbar(
            progress_frame,
            length=650,
            mode="determinate"
        )
        self.progress.pack(pady=5)
        
        # ================= ACTION BUTTONS =================
        action_frame = ttk.Frame(self.root)
        action_frame.pack(pady=10)
        
        self.generate_btn = ttk.Button(
            action_frame,
            text="🎵 Generate Voice",
            command=self.generate_voice,
            width=20
        )
        self.generate_btn.pack(side="left", padx=10)
        
        self.play_output_btn = ttk.Button(
            action_frame,
            text="▶ Play Output",
            command=self.play_output,
            width=20,
            state="disabled"
        )
        self.play_output_btn.pack(side="left", padx=10)

    # ================= PLACEHOLDER HANDLERS =================
    def clear_placeholder(self, event):
        if self.text.get("1.0", "end").strip() == "Enter the text you want to generate in the selected voice...":
            self.text.delete("1.0", "end")
            self.text.config(fg="black")
    
    def add_placeholder(self, event):
        if not self.text.get("1.0", "end").strip():
            self.text.insert("1.0", "Enter the text you want to generate in the selected voice...")
            self.text.config(fg="gray")
    
    # ================= SLIDER UPDATES =================
    def update_speed_label(self, val):
        self.speed_label.config(text=f"{float(val):.1f}x")
    
    def update_pitch_label(self, val):
        self.pitch_label.config(text=f"{float(val):.1f}x")
    
    # ================= MODEL LOADING =================
    def load_model_with_ui(self):
        load_model()
        if model is not None:
            self.status_label.config(
                text="✅ Model loaded successfully!",
                foreground="green"
            )
        else:
            self.status_label.config(
                text="❌ Failed to load model",
                foreground="red"
            )
    
    # ================= VOICE MANAGEMENT =================
    def refresh_voices(self):
        voices = [f for f in os.listdir(VOICE_DIR) if f.endswith(".wav")]
        self.voice_combo["values"] = voices
        if voices and not self.voice_var.get():
            self.voice_combo.current(0)
    
    def delete_voice(self):
        if not self.voice_var.get():
            messagebox.showwarning("Warning", "Please select a voice to delete")
            return
        
        if messagebox.askyesno("Confirm", f"Delete voice '{self.voice_var.get()}'?"):
            try:
                os.remove(os.path.join(VOICE_DIR, self.voice_var.get()))
                self.refresh_voices()
                messagebox.showinfo("Success", "Voice deleted")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete: {e}")
    
    def play_voice(self):
        if not self.voice_var.get():
            messagebox.showwarning("Warning", "Please select a voice")
            return
        
        threading.Thread(
            target=play_audio,
            args=(os.path.join(VOICE_DIR, self.voice_var.get()),),
            daemon=True
        ).start()
    
    # ================= RECORDING =================
    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        # Ask for voice name first
        name = simpledialog.askstring(
            "Voice Name",
            "Enter a name for this voice recording:"
        )
        if not name:
            return
        
        self.voice_name = name.strip()
        self.is_recording = True
        self.record_start_time = time.time()
        
        # Update UI
        self.record_btn.config(text="⏹ Stop Recording")
        self.recording_indicator.config(text="🔴 RECORDING")
        
        # Start recorder
        self.recorder = AudioRecorder()
        self.recorder.start_recording()
        
        # Start timer
        self.update_timer()
        
        print(f"[INFO] Recording started: {self.voice_name}")
    
    def stop_recording(self):
        if not self.is_recording:
            return
        
        self.is_recording = False
        elapsed = time.time() - self.record_start_time
        
        # Update UI
        self.record_btn.config(text="🎙 Start Recording")
        self.recording_indicator.config(text="")
        self.timer_label.config(text="")
        
        if elapsed < MIN_RECORD_SECONDS:
            messagebox.showwarning(
                "Recording Too Short",
                f"Please record at least {MIN_RECORD_SECONDS} seconds for best quality."
            )
            self.recorder = None
            return
        
        # Stop and save
        def save_task():
            try:
                audio_data = self.recorder.stop_recording()
                if audio_data is not None and len(audio_data) > 0:
                    path = os.path.join(VOICE_DIR, f"{self.voice_name}.wav")
                    self.recorder.save_recording(path, audio_data)
                    
                    self.root.after(0, lambda: self.refresh_voices())
                    self.root.after(0, lambda: messagebox.showinfo(
                        "Success",
                        f"Voice saved as '{self.voice_name}.wav'\nDuration: {elapsed:.1f}s"
                    ))
                    print(f"[INFO] Recording saved: {path}")
                else:
                    self.root.after(0, lambda: messagebox.showerror(
                        "Error",
                        "No audio data recorded"
                    ))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror(
                    "Error",
                    f"Failed to save recording: {e}"
                ))
        
        threading.Thread(target=save_task, daemon=True).start()
    
    def update_timer(self):
        if self.is_recording:
            elapsed = time.time() - self.record_start_time
            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            self.timer_label.config(text=f"{mins:02d}:{secs:02d}")
            self.root.after(100, self.update_timer)
    
    def upload_voice(self):
        file = filedialog.askopenfilename(
            title="Select WAV file",
            filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
        )
        if not file:
            return
        
        name = simpledialog.askstring("Voice Name", "Save voice as:")
        if not name:
            return
        
        name = name.strip()
        dest = os.path.join(VOICE_DIR, f"{name}.wav")
        
        try:
            # Copy file
            with open(file, "rb") as fsrc, open(dest, "wb") as fdst:
                fdst.write(fsrc.read())
            
            self.refresh_voices()
            messagebox.showinfo("Success", f"Voice uploaded as '{name}.wav'")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to upload: {e}")
    
    # ================= VOICE GENERATION =================
    def generate_voice(self):
        # Validation
        if not self.voice_var.get():
            messagebox.showerror("Error", "Please select a voice")
            return
        
        if model is None:
            if model_loading:
                messagebox.showwarning("Warning", "Model is still loading, please wait...")
            else:
                messagebox.showerror("Error", "Model failed to load")
            return
        
        text = self.text.get("1.0", "end").strip()
        if not text or text == "Enter the text you want to generate in the selected voice...":
            messagebox.showerror("Error", "Please enter text to generate")
            return
        
        # Disable button
        self.generate_btn.config(state="disabled")
        self.progress["value"] = 0
        self.progress_label.config(text="Preparing...")
        
        def generation_task():
            try:
                # Progress updates
                self.root.after(0, lambda: self.progress.config(value=10))
                self.root.after(0, lambda: self.progress_label.config(
                    text="Loading voice sample..."
                ))
                
                voice_path = os.path.join(VOICE_DIR, self.voice_var.get())
                
                self.root.after(0, lambda: self.progress.config(value=30))
                self.root.after(0, lambda: self.progress_label.config(
                    text="Generating speech..."
                ))
                
                # Generate with Chatterbox Multilingual
                # Note: audio_prompt_path is the correct parameter
                output = model.generate(
                    text=text,
                    audio_prompt_path=voice_path,
                    language_id=LANGUAGES[self.lang.get()]
                )
                
                self.root.after(0, lambda: self.progress.config(value=70))
                self.root.after(0, lambda: self.progress_label.config(
                    text="Saving output..."
                ))
                
                # Save output
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = os.path.join(
                    OUTPUT_DIR,
                    f"output_{self.voice_var.get().replace('.wav', '')}_{timestamp}.wav"
                )
                
                torchaudio.save(output_path, output.cpu(), SAMPLE_RATE)
                
                self.root.after(0, lambda: self.progress.config(value=100))
                self.root.after(0, lambda: self.progress_label.config(
                    text="✅ Generation complete!"
                ))
                
                self.last_output = output_path
                
                # Enable play button
                self.root.after(0, lambda: self.play_output_btn.config(state="normal"))
                self.root.after(0, lambda: messagebox.showinfo(
                    "Success",
                    f"Voice generated successfully!\n\nSaved to:\n{output_path}"
                ))
                
                print(f"[INFO] Generated: {output_path}")
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror(
                    "Error",
                    f"Generation failed:\n{str(e)}"
                ))
                print(f"[ERROR] Generation failed: {e}")
                import traceback
                traceback.print_exc()
            finally:
                self.root.after(0, lambda: self.generate_btn.config(state="normal"))
                self.root.after(0, lambda: self.progress.config(value=0))
        
        threading.Thread(target=generation_task, daemon=True).start()
    
    def play_output(self):
        if self.last_output and os.path.exists(self.last_output):
            threading.Thread(
                target=play_audio,
                args=(self.last_output,),
                daemon=True
            ).start()
        else:
            messagebox.showwarning("Warning", "No output file available")

# ================= ENTRY POINT =================
if __name__ == "__main__":
    root = tk.Tk()
    app = VoiceClonerApp(root)
    root.mainloop()