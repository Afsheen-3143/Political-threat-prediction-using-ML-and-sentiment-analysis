   threat_map = {
            'Neutral': 'Neutral Political Threat',
            'Threat': 'High Political Threat',
            'Safe': 'Low Political Threat'
            
        }
        threat_level = threat_map.get(prediction, 'Unknown Threat')