# Module 3.7: Neural Networks & Deep Learning — Google Colab Setup

## Why Google Colab?

Training neural networks requires significant computational power. On a typical laptop, training even a small model can take hours or days. **Google Colab provides free access to GPU (graphics processing units)**, which accelerate training from hours to minutes. For this module, you'll use Colab exclusively so you can focus on learning the concepts rather than waiting for your laptop to compute.

## Accessing Google Colab

1. Open your web browser and go to **https://colab.research.google.com**
2. Sign in with your Google account (create one free if you don't have it)
3. You should see a "Welcome to Colaboratory" notebook — this confirms you're in

## Opening Course Notebooks in Colab

The course notebooks are stored on GitHub. To open them:

1. In Colab, click **File** → **Open notebook**
2. Click the **GitHub** tab at the top
3. Paste the course repository URL (your instructor will provide this)
4. Select the notebook you want to work with from the list
5. Click on it to open it in Colab

That's it! You now have a copy you can edit and run.

## Enabling GPU (Critical First Step)

Without GPU, training will be slow. Enable it now:

1. Click **Runtime** at the top menu
2. Click **Change runtime type**
3. A dialog box appears — under "Hardware accelerator", select **GPU**
4. Click **Save**

The Colab environment will restart with GPU enabled.

## Smoke Test: Verify GPU is Working

Run this code cell to confirm PyTorch can access the GPU:

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
```

**Expected output:**
```
PyTorch version: 2.x.x
GPU available: True
GPU device: (name of GPU, often NVIDIA K80 or T4)
```

If `GPU available: False`, go back to Runtime → Change runtime type and ensure GPU is selected. Then reconnect and try again.

## Important: Saving Your Work

Colab sessions timeout after approximately **90 minutes of inactivity**. If this happens, your unsaved work is lost. **Save regularly:**

1. Click **File** → **Save a copy in Drive**
2. This creates a backup in your Google Drive
3. You can always reopen it from Colab

Alternatively, download your notebook:
- Click **File** → **Download** → **Download .ipynb**

## Troubleshooting GPU Issues

**Problem: "GPU available: False"**
- Solution 1: Disconnect and reconnect the runtime
  - Click Runtime → Disconnect and delete runtime
  - Then run a code cell to reconnect with GPU
- Solution 2: Switch to a different GPU type
  - Runtime → Change runtime type → Hardware accelerator → GPU (sometimes Colab offers T4 or K80; try the other)

**Problem: "CUDA out of memory" during training**
- Solution: Reduce batch size (e.g. change `batch_size=256` to `batch_size=64`)
- Or reduce model size (fewer hidden layers or neurons)

**Problem: Session keeps timing out**
- Solution: Save to Drive more frequently, or download your notebook and reopen it

## Next Steps

Once you've verified GPU works with the smoke test above, you're ready to start the lesson. Open the first lesson notebook for Module 3.7 and jump in!
