import pandas as pd
df = pd.read_csv("AppleStore.csv")
 
social_apps = df[df["prime_genre"] == "Social Networking"]
 
top5_social = social_apps.sort_values(by="rating_count_tot", ascending=False).head(5)
 
print("\nTop 5 most downloaded apps in 'Social Networking':")
report = top5_social[["track_name", "rating_count_tot", "user_rating"]].rename(
    columns={
        "track_name": "App Name",
        "rating_count_tot": "Total Downloads (rating count)",
        "user_rating": "User Rating",
    }
)
print(report.to_string(index=False))