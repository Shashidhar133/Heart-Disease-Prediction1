from django import forms


class HeartPredictionForm(forms.Form):

    age = forms.IntegerField(
        min_value=1,
        max_value=120,
        label="Age"
    )

    sex = forms.ChoiceField(
        choices=[
            (1, "Male"),
            (0, "Female"),
        ],
        label="Sex"
    )

    cp = forms.ChoiceField(
        choices=[
            (0, "Typical Angina"),
            (1, "Atypical Angina"),
            (2, "Non-anginal Pain"),
            (3, "Asymptomatic"),
        ],
        label="Chest Pain Type"
    )

    trestbps = forms.FloatField(
        min_value=50,
        max_value=250,
        label="Resting Blood Pressure"
    )

    chol = forms.FloatField(
        min_value=50,
        max_value=700,
        label="Cholesterol"
    )

    fbs = forms.ChoiceField(
        choices=[
            (0, "No"),
            (1, "Yes"),
        ],
        label="Fasting Blood Sugar > 120 mg/dl"
    )

    restecg = forms.ChoiceField(
        choices=[
            (0, "Normal"),
            (1, "ST-T Wave Abnormality"),
            (2, "Left Ventricular Hypertrophy"),
        ],
        label="Resting ECG"
    )

    thalach = forms.FloatField(
        min_value=50,
        max_value=250,
        label="Maximum Heart Rate"
    )

    exang = forms.ChoiceField(
        choices=[
            (0, "No"),
            (1, "Yes"),
        ],
        label="Exercise Induced Angina"
    )

    oldpeak = forms.FloatField(
        min_value=0,
        max_value=10,
        label="ST Depression"
    )

    slope = forms.ChoiceField(
        choices=[
            (0, "Upsloping"),
            (1, "Flat"),
            (2, "Downsloping"),
        ],
        label="ST Slope"
    )

    ca = forms.ChoiceField(
        choices=[
            (0, "0"),
            (1, "1"),
            (2, "2"),
            (3, "3"),
        ],
        label="Number of Major Vessels"
    )

    thal = forms.ChoiceField(
        choices=[
            (0, "Normal"),
            (1, "Fixed Defect"),
            (2, "Reversible Defect"),
        ],
        label="Thalassemia"
    )