# Praat script to extract audio features
# Usage: praat --run extract_features.praat input.wav output.txt [pitch_floor] [pitch_ceiling]

form Extract Audio Features
    sentence InputFile
    sentence OutputFile
    real PitchFloor 75
    real PitchCeiling 600
endform

# Read audio file
Read from file: inputFile$
sound = selected("Sound")

# Pitch analysis
To Pitch: 0.01, pitchFloor, pitchCeiling
pitch = selected("Pitch")

# Create PointProcess
selectObject: sound
To PointProcess (periodic, cc): pitchFloor, pitchCeiling
pointProcess = selected("PointProcess")

# Voice report
selectObject: sound, pitch, pointProcess
voiceReport$ = Voice report: 0, 0, pitchFloor, pitchCeiling, 1.3, 1.6, 0.03, 0.45

# Jitter and Shimmer
jitter_local = extractNumber(voiceReport$, "Jitter (local): ")
jitter_local_absolute = extractNumber(voiceReport$, "Jitter (local, absolute): ")
jitter_rap = extractNumber(voiceReport$, "Jitter (rap): ")
jitter_ppq5 = extractNumber(voiceReport$, "Jitter (ppq5): ")
jitter_ddp = extractNumber(voiceReport$, "Jitter (ddp): ")

shimmer_local = extractNumber(voiceReport$, "Shimmer (local): ")
shimmer_local_db = extractNumber(voiceReport$, "Shimmer (local, dB): ")
shimmer_apq3 = extractNumber(voiceReport$, "Shimmer (apq3): ")
shimmer_apq5 = extractNumber(voiceReport$, "Shimmer (apq5): ")
shimmer_apq11 = extractNumber(voiceReport$, "Shimmer (apq11): ")
shimmer_dda = extractNumber(voiceReport$, "Shimmer (dda): ")

# HNR
hnr_mean = extractNumber(voiceReport$, "Mean harmonics-to-noise ratio: ")

# Fundamental frequency
mean_pitch = extractNumber(voiceReport$, "Mean pitch: ")
std_dev_pitch = extractNumber(voiceReport$, "Standard deviation: ")
min_pitch = extractNumber(voiceReport$, "Minimum pitch: ")
max_pitch = extractNumber(voiceReport$, "Maximum pitch: ")

# Formants
selectObject: sound
To Formant (burg): 0.0, 5, 5500, 0.025, 50
formant = selected("Formant")

# Mean of first three formants
formant1_mean = 0
formant2_mean = 0
formant3_mean = 0
formant1_count = 0
formant2_count = 0
formant3_count = 0

# Adaptive sampling: larger step for long audio, cap sample count
total_duration = Get total duration
# At most 1000 samples
max_samples = 1000

# Adjust step size by duration
if total_duration > 10
    t_step = total_duration / max_samples
else
    # Short audio: 0.01 s step
    t_step = 0.01
endif

# Minimum step 0.01 s
if t_step < 0.01
    t_step = 0.01
endif

t = 0
sample_count = 0

while t <= total_duration and sample_count < max_samples
    f1 = Get value at time: 1, t, "Hertz", "Linear"
    f2 = Get value at time: 2, t, "Hertz", "Linear"
    f3 = Get value at time: 3, t, "Hertz", "Linear"
    
    if f1 <> undefined
        formant1_mean = formant1_mean + f1
        formant1_count = formant1_count + 1
    endif
    if f2 <> undefined
        formant2_mean = formant2_mean + f2
        formant2_count = formant2_count + 1
    endif
    if f3 <> undefined
        formant3_mean = formant3_mean + f3
        formant3_count = formant3_count + 1
    endif
    
    t = t + t_step
    sample_count = sample_count + 1
endwhile

if formant1_count > 0
    formant1_mean = formant1_mean / formant1_count
else
    formant1_mean = undefined
endif

if formant2_count > 0
    formant2_mean = formant2_mean / formant2_count
else
    formant2_mean = undefined
endif

if formant3_count > 0
    formant3_mean = formant3_mean / formant3_count
else
    formant3_mean = undefined
endif

# Write output file
deleteFile: outputFile$
appendFileLine: outputFile$, "Jitter (local): " + string$(jitter_local)
appendFileLine: outputFile$, "Jitter (local, absolute): " + string$(jitter_local_absolute)
appendFileLine: outputFile$, "Jitter (rap): " + string$(jitter_rap)
appendFileLine: outputFile$, "Jitter (ppq5): " + string$(jitter_ppq5)
appendFileLine: outputFile$, "Jitter (ddp): " + string$(jitter_ddp)
appendFileLine: outputFile$, "Shimmer (local): " + string$(shimmer_local)
appendFileLine: outputFile$, "Shimmer (local, dB): " + string$(shimmer_local_db)
appendFileLine: outputFile$, "Shimmer (apq3): " + string$(shimmer_apq3)
appendFileLine: outputFile$, "Shimmer (apq5): " + string$(shimmer_apq5)
appendFileLine: outputFile$, "Shimmer (apq11): " + string$(shimmer_apq11)
appendFileLine: outputFile$, "Shimmer (dda): " + string$(shimmer_dda)
appendFileLine: outputFile$, "HNR (mean): " + string$(hnr_mean)
appendFileLine: outputFile$, "Mean pitch: " + string$(mean_pitch)
appendFileLine: outputFile$, "Std dev pitch: " + string$(std_dev_pitch)
appendFileLine: outputFile$, "Min pitch: " + string$(min_pitch)
appendFileLine: outputFile$, "Max pitch: " + string$(max_pitch)
appendFileLine: outputFile$, "Formant1 (mean): " + string$(formant1_mean)
appendFileLine: outputFile$, "Formant2 (mean): " + string$(formant2_mean)
appendFileLine: outputFile$, "Formant3 (mean): " + string$(formant3_mean)

# Cleanup
select all
Remove
