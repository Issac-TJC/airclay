BOOST_METHODS = {
    "gru-boost": "weak_fixed_boost",
    "gru-learned-boost": "learned_boost",
    "gru-ranked-boost": "ranked_boost",
}
BACKENDS = ("rules", "mlp", "gru", "tcn", *BOOST_METHODS)
