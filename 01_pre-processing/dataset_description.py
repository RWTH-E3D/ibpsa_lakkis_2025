# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

#Set font properties to match Thesis
plt.rc('font', family='Times New Roman', size=20)

#Import Dataset
metadata = pd.read_csv("C:/Users/omarl/OneDrive/Dokumente/Ellakkis_submission/pre-processing//metadata.txt")

#The following code was taken from the Building data genome project 2 : notebooks/01_EDA-metadata.ipynb
primary = metadata["primaryspaceusage"].value_counts()
timezone = metadata["timezone"].value_counts()
temp = pd.melt(metadata[["building_id", "electricity", "hotwater", "chilledwater", "steam", "water", "irrigation", "gas", "solar"]],
               id_vars="building_id", var_name="meter")
temp = temp[temp['value'] == "Yes"]
meter_counts = temp["meter"].value_counts()

#Plot Primary usage
plt.figure(figsize=(16, 5))  
bars = plt.bar(primary.index, primary.values, color='black')
plt.xlabel('Primary Use Category')
plt.ylabel('Count')
plt.xticks(rotation=45, ha="right", fontsize=18)
plt.subplots_adjust(bottom=0.5)
plt.savefig('primary_use_category.pdf', format='pdf')
plt.tight_layout() 
plt.show()

#Plot timezone
plt.figure(figsize=(16, 5))
bars = plt.bar(timezone.index, timezone.values, color='black')
plt.xlabel('Timezone')
plt.ylabel('Count')
plt.xticks(rotation=45, ha="right", fontsize=18)
plt.subplots_adjust(bottom=0.3)
plt.savefig('timezone.pdf', format='pdf')
plt.tight_layout()
plt.show()

#Plot meters type
plt.figure(figsize=(16, 5))
bars = plt.bar(meter_counts.index, meter_counts.values, color='black')
plt.xlabel('Meter Type')
plt.ylabel('Count')
plt.xticks(rotation=45, ha="right", fontsize=18)
plt.subplots_adjust(bottom=0.3)
plt.savefig('meters.pdf', format='pdf')
plt.tight_layout()
plt.show()