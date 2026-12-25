# How the simulator compares with published values

The rPET line is simulated. This table shows which of its numbers agree with published sources and which are still assumptions.

| Quantity | In the simulator | Published | Match |
|---|---|---|---|
| Lowest acceptable IV | 0.72 dL/g | Flakes above 0.70 [1]; recycled pellets about 0.70 to 0.90 [2] | Within range |
| IV of incoming flakes | 0.755 to 0.825 dL/g | Virgin bottle PET about 0.80 [3]; flakes 0.5 to 0.8 [2] | At the high end |
| Water in incoming flakes | about 0.28% | 0.6% in untreated flakes [2] | Lower than this source |
| Dryer temperature | 140 to 175 °C | 149 to 177 °C for 4 to 8 hours [4] | Mostly within range |
| Water after drying | about 35 ppm | Target 30 to 50 ppm or less [4] | Within range |
| Dryer air dew point | about −38 °C | −29 to −40 °C [4] | Within range |
| Extruder temperature | 274 to 292 °C | 250 to 280 °C barrel profile [3] | Hotter than this source |
| Heat breakdown, activation energy | 180 kJ/mol | 176 kJ/mol for chain breaking in the melt [1] | Close |
| Melt viscosity and molar mass | power of 3.4 | power of 3.4 [5] | Same |

**A check against a real experiment.** In [3], bottle PET fell from about 0.80 to 0.65 dL/g after four passes through an extruder, 8 minutes in total. The simulator's equations give 0.64 to 0.69 for the same treatment at 278 °C, assuming 50 to 30 ppm of water before each pass. The paper does not state the water content, so this supports the equations but does not prove them.

**Still assumptions, with no source found:** energy use per kg, drying speed, sensor noise and drift, how often feed lots change, how operators behave, how faults develop, lab timing, and the constants linking IV to molar mass.

## Sources

1. Fiorillo et al. 2024, [Molecular and material property variations during the ideal degradation and mechanical recycling of PET](https://pubs.rsc.org/en/content/articlehtml/2024/su/d4su00485j). It reports the 176 kJ/mol value from Härth et al.
2. US patent 12552911, [Preparation of recycled PET pellets, and bottles formed therefrom](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12552911).
3. Straková et al. 2026, [Effects of Repeated Thermo-Mechanical Processing on Bottle-Grade PET](https://pmc.ncbi.nlm.nih.gov/articles/PMC12899093/), *Polymers* 18(3):416.
4. Plastics Technology, [How to keep moisture away from your APET sheet line](https://ptonline.com/articles/tips-and-techniques-how-to-keep-moisture-away-from-your-apet-sheet-line). Converted from °F.
5. Cusano et al. 2023, [Rheology of Recycled PET](https://pmc.ncbi.nlm.nih.gov/articles/PMC10179504/), *Materials* 16(9):3358.
