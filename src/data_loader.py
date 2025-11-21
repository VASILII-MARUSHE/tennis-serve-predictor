
import pandas as pd

def load_and_merge_data(data_path: str) -> pd.DataFrame:
    match = pd.read_csv(f"{data_path}/match.csv")
    player = pd.read_csv(f"{data_path}/player.csv")
    tournament = pd.read_csv(f"{data_path}/tournament.csv")

    match = match.merge(player, on="player_id", how="left")
    match = match.merge(tournament, on="tour_id", how="left")
    return match
