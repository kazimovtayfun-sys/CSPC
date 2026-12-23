# PW5 · Earthquake distance and magnitude

**B was closer to the station. A was stronger.** The gap between the first two arrivals was almost twice as long in A. Even at that greater distance, A produced about 2.64 times the peak horizontal speed of B.

| Record | P (s) | S (s) | S − P (s) | Distance (km) | Origin (s) | PGV (cm/s) | Magnitude |
|:--|--:|--:|--:|--:|--:|--:|--:|
| [A](data/seismogram_A.csv) | 108.42 | 144.08 | 35.66 | 306.13 | 59.04 | 1.51049 | 6.66 |
| [B](data/seismogram_B.csv) | 84.25 | 102.43 | 18.18 | 156.07 | 59.08 | 0.57113 | 5.36 |

Times are relative to the start of each recording. A one-second uncertainty in the S arrival gives **±8.58 km** in either distance. One station gives a source distance but leaves the direction undetermined.

[Event measurements](results/events.csv) · [Text report](results/report.txt) · [Analysis code](analyse.py) · [Figures](figures.py)

## Reproduce the results

From `PW5/` in a Python 3.12 environment, install the packages once and run the workflow.

```bash
python -m pip install -r requirements.txt
snakemake --cores 1
```

Both recordings are included. To run the steps separately, use `python analyse.py` followed by `python report.py`. The eight figures below use record A. Section 9 applies the same procedure to B.

## 1. The station before and during the earthquake

![Raw vertical, north–south and east–west velocities, with a close view of the first minute](results/01_record.png)

Each file contains 30,000 readings spaced 0.01 s apart, so the sampling frequency is 100 Hz. I multiplied the recorded velocities in m/s by 1,000 for the plots.

The first clear motion near 108 s is strongest on **Z**. Between the two arrivals, the largest absolute vertical velocity is 4.04 mm/s, compared with 0.81 on N and 1.40 on E. After about 144 s the horizontal components dominate, reaching 13.98 mm/s on N and 14.79 mm/s on E. In the first minute the station looks still on the full scale, yet the expanded traces show slow oscillations reaching about 0.007 mm/s.

## 2. Frequencies in the vertical record

![FFT by index and signed frequency, with the full and quiet positive-frequency spectra on logarithmic axes](results/02_spectra.png)

The FFT gives a complex coefficient for each bin. Its magnitude gives the plotted amplitude after scaling by $2/N$. Array indices alone hide the units and put the negative frequencies at the far end. `fftfreq` maps each bin to hertz using the sample spacing. Sorting both arrays with `fftshift` puts zero in the middle. Because Z is real, opposite frequencies have complex-conjugate coefficients and equal amplitudes.

The quiet spectrum peaks at **0.15 Hz** (a period of about 6.7 s). About 98% of the first minute's squared FFT amplitude lies between 0.1 and 0.5 Hz. This is the background microseism.

During the earthquake the spectrum rises across a much wider band. Roughly 90% of the full record's vertical signal power lies below 3 Hz. The **0.5–3 Hz** band stands out above the background, with a tail extending through 10 Hz and beyond. Strong long-period motion also overlaps the microseism band. These percentages use sums of squared FFT magnitudes within each record, divided by the sum over all frequencies.

## 3. Reconstructing and filtering the signal

![Raw Z, its 0.5–10 Hz component and the removed signal on the same velocity scale](results/03_filter.png)

`np.allclose(np.fft.ifft(np.fft.fft(z)).real, z)` returned `True`. The inverse transform recovers the waveform from its amplitudes and phases. That check gives a baseline for attributing changes in the reconstructed trace to the frequencies removed.

I kept bins satisfying $0.5 \leq |f| \leq 10$ Hz on all three channels. Masking both signs preserves conjugate symmetry. The lower cut-off removes most of the slow background, and only 1.44% of the full Z power lies above the upper cut-off. This leaves a useful band for timing the arrivals.

The difference `Z − filtered Z` contains fast fluctuations around the first arrival and much slower swings after the S arrival. Those large swings show the cost of the lower cut-off. About 57.5% of the full Z power lies below 0.5 Hz, including genuine earthquake motion. I therefore used the raw channels for the spectrogram and peak ground velocity.

## 4. Choosing an envelope window

![Three moving-average windows on filtered Z, shown for the full record and around the P arrival](results/04_envelopes.png)

I averaged the absolute filtered Z velocity over 50 samples (0.5 s). For the horizontal envelope I first combined the filtered components at each instant as $H=\sqrt{N^2+E^2}$, then averaged H over the same window. Taking the absolute value or horizontal speed stops positive and negative swings from cancelling.

At 0.05 s the line follows individual oscillations and has many narrow peaks. At 5 s the centred average spreads the first pulse into earlier samples. Using 5% of each curve's own maximum, the 5 s curve crosses at 106.49 s, almost two seconds before the 0.5 s curve. The middle window smooths the individual swings while keeping the rise distinct.

## 5. Picking the arrivals

![Filtered channels with P and S markers, threshold lines and the largest horizontal envelope peak](results/05_arrivals.png)

The dotted horizontal lines in the bottom panel mark the two thresholds.

| Phase | First qualifying sample | Threshold (mm/s) | Pick (s) |
|:--|:--|--:|--:|
| P | Z envelope exceeds 5% of its maximum | 0.0928 | 108.42 |
| S | More than 2 s after P, horizontal envelope exceeds 10% of its maximum | 0.8050 | 144.08 |

The two-second gap keeps the S search away from the initial P pulse. I used `find_peaks` on the horizontal envelope and selected the highest local peak. It occurs at **152.03 s**, 7.95 s after the S onset. Shaking can continue to build after the wave arrives. Counting this extra time as travel time would exaggerate the distance.

## 6. Distance and origin time

![Inferred distance using the S onset versus the later horizontal envelope maximum](results/06_distance.png)

The two waves travel the same distance. Subtracting their arrival times cancels the unknown origin time. With $v_P=6.2$ km/s and $v_S=3.6$ km/s,

$$
R=\frac{t_S-t_P}{1/v_S-1/v_P}
  =35.66\times8.5846\ \mathrm{km}
  \approx306.13\ \mathrm{km}.
$$

One extra second in the S pick adds 8.5846 km if P and both speeds stay fixed. Using the peak would give 374.38 km, an overestimate of **68.25 km**. Subtracting P's travel time gives the origin $t_0=t_P-R/v_P=59.04$ s after recording began.

## 7. The changing frequency content

![Raw vertical spectrogram up to 10 Hz, with P and S markers and a separate trace of motion below 0.5 Hz](results/07_spectrogram.png)

The raw Z spectrogram uses 256-sample windows lasting 2.56 s. Bright colours show greater power density on a decibel scale.

- **P, around 108 s.** The first burst reaches the highest frequencies in the plot, extending to 10 Hz.
- **S, around 144 s.** A second burst has more power at the low end, especially below about 3 Hz.
- **Surface waves.** Large, slow oscillations are particularly clear around 160–180 s. They overlap the decaying S motion and have the lowest frequencies.

The bin spacing is about 0.39 Hz, so a 0.15 Hz oscillation cannot be resolved precisely in these short windows. The lower trace isolates the slow motion to help identify it. A single FFT gives the overall frequency content, while the spectrogram also shows the order and duration of the bursts.

## 8. Magnitude from peak ground velocity

![Unfiltered horizontal speed, with the peak used in the magnitude formula marked at 152.23 seconds](results/08_magnitude.png)

The largest simultaneous horizontal speed in A occurs at **152.23 s**. Smoothing and filtering shift the peak slightly, so I used the original components to compute $\mathrm{PGV}=100\max_t\sqrt{N(t)^2+E(t)^2}=1.51049$ cm/s. With R in kilometres, the supplied calibration gives

$$
M=\frac{\log_{10}(1.51049)+\log_{10}(306.12738)+1.0}{0.55}
  \approx6.66.
$$

The distance term compensates for weakening motion as the waves travel. Under this calibration, doubling the distance halves PGV for a fixed event. Omitting the distance correction would make the farther station estimate a magnitude lower by $\log_{10}(2)/0.55\approx0.55$.

At fixed distance, increasing M by one increases $\log_{10}(\mathrm{PGV})$ by 0.55. The resulting factor is $10^{0.55}\approx3.55$, so the larger event would produce **5.36 cm/s** at A's distance. The factor follows the coefficient in this network's formula.

## 9. Applying the procedure to B

The [analysis script](analyse.py) calls `analyse(csv_file)` once per recording with identical cut-offs, window lengths, speeds and threshold fractions. It saves the scalar estimates in [events.csv](results/events.csv). The [report script](report.py) reads that table to produce [report.txt](results/report.txt).

The 18.18 s gap for B gives 156.07 km, about 150 km closer than A. B also has a smaller raw PGV despite being closer. The distance correction gives magnitudes of 5.36 for B and 6.66 for A, a difference of 1.30 units.

## 10. Testing the workflow

The [Snakefile](Snakefile) lists both data files and the analysis and plotting code as inputs to `analyse`. The `report` rule depends on the event table and its own script. The `all` target requests the table, all eight figures and the text report.

| Test in a working copy | Observed result |
|:--|:--|
| Start with no `results/` directory | `analyse` generated the CSV and figures. `report` wrote the summary. `all` completed. |
| Run `snakemake --cores 1` again | Snakemake reported “Nothing to be done” because every requested file was present and up to date. |
| Change only the heading in `report.py` | `report` and `all` ran. The report changed and the event table had the same checksum. |
| Change the upper cut-off from 10 to 8 Hz in `analyse.py` | `analyse`, `report` and `all` ran. A's P pick moved from 108.42 to 108.36 s and its estimated distance changed to 306.64 km. |

This lets a wording change skip signal processing while a new filter setting updates every dependent result. The submitted figures, event table and report use the original **10 Hz** upper cut-off.
