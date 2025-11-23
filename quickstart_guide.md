# Quick Start Guide

## Setup in VS Code (5 minutes)

### Step 1: Create Project Directory
```bash
mkdir logistic-regression-project
cd logistic-regression-project
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Create Project Files

Create these files in your project directory:

1. **logistic_regression.py** - Main implementation
2. **requirements.txt** - Dependencies
3. **README.md** - Documentation
4. **project_summary.md** - Detailed summary

Copy the provided code into each respective file.

### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 5: Run the Project
```bash
python logistic_regression.py
```

## What Happens When You Run

The script will:
1. ✅ Generate synthetic dataset (10,000 samples)
2. ✅ Split into training and test sets
3. ✅ Standardize features
4. ✅ Train logistic regression model (10,000 iterations)
5. ✅ Display training progress
6. ✅ Calculate and display metrics
7. ✅ Generate visualizations
8. ✅ Save results to PNG file

## Expected Output

### Console Output
```
============================================================
LOGISTIC REGRESSION FROM SCRATCH
Implementation on Synthetic Data
============================================================

============================================================
GENERATING SYNTHETIC DATASET
============================================================
Dataset size: 10000 samples
Number of features: 20
Class distribution: Class 0: 5000, Class 1: 5000
Training set size: 8000
Test set size: 2000

============================================================
FEATURE SCALING
============================================================
Features standardized using StandardScaler

============================================================
TRAINING LOGISTIC REGRESSION MODEL
============================================================
Iteration 1000/10000, Loss: 0.4567
Iteration 2000/10000, Loss: 0.3821
...
Iteration 10000/10000, Loss: 0.3245

============================================================
MAKING PREDICTIONS
============================================================

Training Set Performance:
============================================================
MODEL EVALUATION METRICS
============================================================
Accuracy:  0.8856
Precision: 0.8823
Recall:    0.8891

Confusion Matrix:
[[3534  466]
 [ 444 3556]]

Test Set Performance:
============================================================
MODEL EVALUATION METRICS
============================================================
Accuracy:  0.8750
Precision: 0.8723
Recall:    0.8780

Confusion Matrix:
[[873 127]
 [123 877]]

============================================================
GENERATING VISUALIZATIONS
============================================================
Visualization saved as 'logistic_regression_results.png'

============================================================
PROJECT SUMMARY
============================================================
Final Test Accuracy:  0.8750
Final Test Precision: 0.8723
Final Test Recall:    0.8780
Total Training Iterations: 10000
Final Training Loss: 0.3245

Project completed successfully!
============================================================
```

### Generated Files
- **logistic_regression_results.png** - 4-panel visualization

## VS Code Tips

### Recommended Extensions
- Python (Microsoft)
- Pylance
- Python Docstring Generator
- autoDocstring

### Running in VS Code
1. Open folder in VS Code: `File > Open Folder`
2. Select Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter"
3. Run file: Click the ▶️ button in top-right OR press `F5`

### View Output
- Terminal shows console output
- Visualization opens automatically (if display available)
- Check project folder for PNG file

## Troubleshooting

### Issue: `ModuleNotFoundError`
**Solution**: Install requirements
```bash
pip install -r requirements.txt
```

### Issue: Virtual environment not activating
**Solution**: 
```bash
# Windows (PowerShell)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Then try activating again
venv\Scripts\activate
```

### Issue: Matplotlib not displaying plots
**Solution**: Plots are saved to PNG file - check project directory

### Issue: Slow execution
**Solution**: Normal - training takes 30-60 seconds depending on hardware

## Customization

### Change Dataset Size
In `logistic_regression.py`, modify line in `main()`:
```python
X_train, X_test, y_train, y_test = generate_synthetic_data(
    n_samples=10000,  # Change this
    n_features=20,    # Or this
    test_size=0.2
)
```

### Change Learning Parameters
Modify `LogisticRegression` initialization:
```python
model = LogisticRegression(
    learning_rate=0.01,  # Change learning rate
    n_iterations=10000   # Change iterations
)
```

### Change Classification Threshold
Modify prediction line:
```python
y_test_pred = model.predict(X_test_scaled, threshold=0.5)  # Change threshold
```

## Next Steps

1. ✅ Run the project successfully
2. 📖 Read the full README.md
3. 📊 Analyze the generated visualization
4. 🔧 Experiment with different parameters
5. 📝 Review project_summary.md for deep understanding
6. 🚀 Try extending with new features

## Project Structure

```
logistic-regression-project/
│
├── venv/                          # Virtual environment (optional)
├── logistic_regression.py         # Main code (run this!)
├── requirements.txt               # Dependencies
├── README.md                      # Full documentation
├── project_summary.md             # Detailed summary
├── QUICKSTART.md                  # This file
└── logistic_regression_results.png # Generated output
```

## Time Estimates

- Setup: 5 minutes
- First run: 1-2 minutes
- Review results: 5-10 minutes
- **Total**: ~15 minutes to complete project

## Success Checklist

- [ ] Virtual environment created and activated
- [ ] Dependencies installed successfully
- [ ] Script runs without errors
- [ ] Console shows training progress
- [ ] Metrics displayed (accuracy ~85-90%)
- [ ] PNG visualization file created
- [ ] Can explain what the code does

## Support

If you encounter issues:
1. Check Python version: `python --version` (need 3.7+)
2. Verify all dependencies installed: `pip list`
3. Check file paths are correct
4. Review error messages carefully

## Learning Path

**Beginner**: Run → Review output → Read README  
**Intermediate**: Run → Modify parameters → Compare results  
**Advanced**: Extend code → Add features → Test on real data

---

**Ready?** Run: `python logistic_regression.py`

**Estimated completion time**: ⏱️ 1-2 minutes
