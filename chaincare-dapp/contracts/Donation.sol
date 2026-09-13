// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/access/Ownable.sol";

interface IDonorBadge {
    function mintBadge(address to, uint256 ngoId, uint256 amount) external;
}

contract Donation is Ownable {
    struct NGO {
        uint256 id;
        string name;
        address payable wallet;
        bool active;
    }

    struct DonationRecord {
        address donor;
        uint256 ngoId;
        uint256 amount;
        uint256 timestamp;
    }

    mapping(uint256 => NGO) public ngos;
    uint256 public ngoCount;
    DonationRecord[] public donationRecords;
    
    mapping(address => uint256) public totalDonatedByDonor;
    mapping(uint256 => uint256) public totalDonatedByNGO;

    IDonorBadge public donorBadgeContract;

    event NGORegistered(uint256 indexed id, string name, address indexed wallet, bool active);
    event NGOActiveStatusChanged(uint256 indexed id, bool active);
    event DonationMade(address indexed donor, uint256 indexed ngoId, uint256 amount, uint256 timestamp);
    event DonorBadgeContractUpdated(address indexed oldContract, address indexed newContract);

    constructor() Ownable(msg.sender) {
        address payable placeholder = payable(msg.sender);
        
        _registerNGOInternal("Food Relief", placeholder, true);
        _registerNGOInternal("Education Fund", placeholder, true);
        _registerNGOInternal("Animal Welfare", placeholder, true);
        _registerNGOInternal("Disaster Relief", placeholder, true);
    }

    function registerNGO(string calldata name, address payable wallet, bool active) external onlyOwner {
        _registerNGOInternal(name, wallet, active);
    }

    function setNGOActive(uint256 ngoId, bool active) external onlyOwner {
        require(ngoId > 0 && ngoId <= ngoCount, "Invalid NGO ID");
        ngos[ngoId].active = active;
        emit NGOActiveStatusChanged(ngoId, active);
    }

    function setDonorBadgeContract(address _badgeContract) external onlyOwner {
        address oldContract = address(donorBadgeContract);
        donorBadgeContract = IDonorBadge(_badgeContract);
        emit DonorBadgeContractUpdated(oldContract, _badgeContract);
    }

    function donateToNGO(uint256 ngoId) external payable {
        require(msg.value > 0, "Donation must be greater than 0");
        NGO memory ngo = ngos[ngoId];
        require(ngo.id == ngoId, "NGO does not exist");
        require(ngo.active, "NGO is not active");

        // Forward the ETH to the NGO's wallet
        (bool success, ) = ngo.wallet.call{value: msg.value}("");
        require(success, "Failed to send ETH to NGO");

        // Store donation record
        donationRecords.push(DonationRecord({
            donor: msg.sender,
            ngoId: ngoId,
            amount: msg.value,
            timestamp: block.timestamp
        }));

        // Update tracking totals
        totalDonatedByDonor[msg.sender] += msg.value;
        totalDonatedByNGO[ngoId] += msg.value;

        emit DonationMade(msg.sender, ngoId, msg.value, block.timestamp);

        // Attempt to mint the badge
        if (address(donorBadgeContract) != address(0)) {
            try donorBadgeContract.mintBadge(msg.sender, ngoId, msg.value) {} catch {
                // If minting fails (e.g. not set up fully or gas limit), donation still succeeds
            }
        }
    }

    function getDonations() external view returns (DonationRecord[] memory) {
        return donationRecords;
    }

    function getNGOs() external view returns (NGO[] memory) {
        NGO[] memory allNGOs = new NGO[](ngoCount);
        for (uint256 i = 1; i <= ngoCount; i++) {
            allNGOs[i - 1] = ngos[i];
        }
        return allNGOs;
    }

    function getTotalByDonor(address donor) external view returns (uint256) {
        return totalDonatedByDonor[donor];
    }

    function getTotalByNGO(uint256 ngoId) external view returns (uint256) {
        return totalDonatedByNGO[ngoId];
    }

    function _registerNGOInternal(string memory name, address payable wallet, bool active) internal {
        ngoCount++;
        ngos[ngoCount] = NGO(ngoCount, name, wallet, active);
        emit NGORegistered(ngoCount, name, wallet, active);
    }
}
