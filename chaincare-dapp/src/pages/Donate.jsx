import React, { useState } from 'react';
import { useWallet } from '../hooks/useWallet';

export default function Donate() {
  const { isConnected, connectWallet, account } = useWallet();
  const [donationAmounts, setDonationAmounts] = useState({});
  const [donatingId, setDonatingId] = useState(null);
  const [successId, setSuccessId] = useState(null);

  const campaigns = [
    {
      id: 1,
      title: "Green Canopy Reforest",
      tagline: "Combating deforestation by planting native species.",
      category: "Environment",
      raised: "4.85 ETH",
      goal: "10 ETH",
      image: "🌲",
      percentage: 48,
    },
    {
      id: 2,
      title: "Clean Water Horizons",
      tagline: "Building filtered water wells for rural classrooms.",
      category: "Humanitarian",
      raised: "12.20 ETH",
      goal: "15 ETH",
      image: "💧",
      percentage: 81,
    },
    {
      id: 3,
      title: "Code for Tomorrow",
      tagline: "Sponsoring laptops and programming courses for local schools.",
      category: "Education",
      raised: "1.10 ETH",
      goal: "5 ETH",
      image: "💻",
      percentage: 22,
    },
  ];

  const handleAmountChange = (id, val) => {
    setDonationAmounts({
      ...donationAmounts,
      [id]: val,
    });
  };

  const handleDonate = (id) => {
    const amt = donationAmounts[id];
    if (!amt || parseFloat(amt) <= 0) {
      alert("Please enter a valid ETH amount.");
      return;
    }
    setDonatingId(id);
    setSuccessId(null);

    // Simulate contract interaction
    setTimeout(() => {
      setDonatingId(null);
      setSuccessId(id);
      setDonationAmounts({
        ...donationAmounts,
        [id]: "",
      });
      // Automatically dismiss success popup after 5 seconds
      setTimeout(() => {
        setSuccessId(null);
      }, 5000);
    }, 2500);
  };

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8 bg-slate-950 text-slate-100 min-h-screen">
      <div className="max-w-3xl mb-12">
        <h1 className="text-3xl font-extrabold tracking-tight sm:text-4xl text-white">
          Active Campaigns
        </h1>
        <p className="mt-3 text-lg text-slate-400">
          Support your favorite NGOs with gasless donations. Select a cause, enter the amount of ETH, and authorize the transaction.
        </p>
      </div>

      {!isConnected && (
        <div className="mb-10 rounded-2xl border border-indigo-500/20 bg-indigo-950/20 p-8 backdrop-blur-sm flex flex-col sm:flex-row items-center justify-between gap-6">
          <div>
            <h3 className="text-lg font-semibold text-white">Wallet Connection Required</h3>
            <p className="mt-1 text-sm text-indigo-200">
              You must connect your web3 wallet to interact with smart contracts on Base Sepolia.
            </p>
          </div>
          <button
            onClick={connectWallet}
            className="whitespace-nowrap rounded-xl bg-indigo-600 hover:bg-indigo-500 px-5 py-2.5 text-sm font-semibold text-white transition-all shadow-md shadow-indigo-500/10 active:scale-95"
          >
            Connect to Donate
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 gap-8 md:grid-cols-2 lg:grid-cols-3">
        {campaigns.map((camp) => (
          <div key={camp.id} className="flex flex-col overflow-hidden rounded-2xl border border-slate-900 bg-slate-900/20 backdrop-blur-xs transition-all duration-300 hover:border-slate-800 hover:-translate-y-1">
            {/* Header Badge */}
            <div className="p-6 pb-4">
              <span className="inline-flex items-center rounded-md bg-indigo-950 px-2 py-1 text-xs font-semibold text-indigo-400 border border-indigo-900/30">
                {camp.category}
              </span>
            </div>

            {/* Title / Description */}
            <div className="flex-1 px-6">
              <div className="flex items-center space-x-3 mb-2">
                <span className="text-4xl">{camp.image}</span>
                <h3 className="text-xl font-bold text-white leading-tight">{camp.title}</h3>
              </div>
              <p className="text-sm text-slate-400 leading-relaxed mt-2">{camp.tagline}</p>
              
              {/* Progress Slider */}
              <div className="mt-6">
                <div className="flex justify-between text-xs font-semibold text-slate-400 mb-1">
                  <span>{camp.raised} raised</span>
                  <span>{camp.goal} goal</span>
                </div>
                <div className="h-2 w-full bg-slate-950 rounded-full overflow-hidden">
                  <div 
                    className="h-full bg-gradient-to-r from-violet-500 to-indigo-500 rounded-full transition-all duration-500"
                    style={{ width: `${camp.percentage}%` }}
                  />
                </div>
                <span className="text-xs text-indigo-400 font-medium block mt-1">{camp.percentage}% funded</span>
              </div>
            </div>

            {/* Donation Form */}
            <div className="p-6 border-t border-slate-900 bg-slate-950/40">
              {successId === camp.id && (
                <div className="mb-4 rounded-lg bg-emerald-950/30 border border-emerald-500/30 p-3 text-xs text-emerald-400 flex items-center space-x-2">
                  <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  <span>Donation of {donationAmounts[camp.id]} ETH successfully simulated!</span>
                </div>
              )}

              <div className="flex gap-2">
                <div className="relative flex-1">
                  <input
                    type="number"
                    step="0.01"
                    min="0.001"
                    disabled={!isConnected || donatingId === camp.id}
                    value={donationAmounts[camp.id] || ""}
                    onChange={(e) => handleAmountChange(camp.id, e.target.value)}
                    placeholder="0.05"
                    className="w-full bg-slate-950 border border-slate-800 focus:border-indigo-500/50 rounded-xl py-2 px-3 pl-8 text-sm text-slate-100 focus:outline-none placeholder-slate-600 disabled:opacity-50 disabled:cursor-not-allowed font-medium"
                  />
                  <span className="absolute left-3.5 top-2 text-sm text-slate-600 font-semibold font-mono">Ξ</span>
                </div>

                <button
                  onClick={() => handleDonate(camp.id)}
                  disabled={!isConnected || donatingId === camp.id}
                  className="rounded-xl bg-slate-900 border border-slate-800 hover:border-indigo-500/50 hover:bg-slate-900 text-sm font-semibold text-white px-5 py-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center space-x-2"
                >
                  {donatingId === camp.id ? (
                    <>
                      <svg className="animate-spin h-4 w-4 text-indigo-400" viewBox="0 0 24 24" fill="none">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                      </svg>
                      <span>Relaying...</span>
                    </>
                  ) : (
                    <span>Donate</span>
                  )}
                </button>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
