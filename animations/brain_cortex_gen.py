import mne
from PIL import Image

brain = mne.viz.Brain(
    subject="fsaverage",
    hemi="lh",
    surf="pial",
    subjects_dir="/path/to/subjects_dir",
    views="lateral",
    background="black",
    size=1200,
    show=False,
)
brain.show_view("lateral")
Image.fromarray(brain.screenshot()).save("brain_cortex.png")
brain.close()